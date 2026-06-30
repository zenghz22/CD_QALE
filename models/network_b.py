"""
models/network_b.py — 网络B：查询自适应路由网络（Query-Adaptive Router）
=========================================================================
接收网络A产出的GOP语义向量和用户的文本Query，
为每个GOP打一个相关性分数 s_i ∈ [0,1]，
取 Top-K 个GOP送往 Pass 3 进行解码。

整体结构：
  文本Query → TextTower → q ∈ ℝ^256    ← 文本语义向量
  GOP向量  → VideoAdaptationLayer → v' ∈ ℝ^256  ← 任务适配后的GOP向量
       [v'; q; v'⊙q; |v'-q|] → ScoringHead → s_i ∈ [0,1]

新手提示：
  - CLIP 是 OpenAI 的视觉-语言预训练模型，已经把文字和图像对齐到同一空间
  - 我们"冻结"CLIP的权重，意味着训练时不更新这63M参数
  - 只训练投影层（~530K参数），让压缩域特征和CLIP文本特征对齐
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
from config import ENC_CFG, RTR_CFG


# ════════════════════════════════════════════════════════════════════════════
# 模块1: TextTower — 文本查询编码器
# ════════════════════════════════════════════════════════════════════════════

class TextTower(nn.Module):
    """
    将文本Query编码为256维向量。

    流程：
      文本 → CLIP Text Encoder(冻结, 63M参数) → 512维
                                                  ↓
                                        线性投影层(可训练, 131K参数)
                                                  ↓
                                         L2归一化 → 256维query向量

    为什么冻结CLIP而不是端到端训练？
    1. CLIP的文本-视觉对齐已经非常强，从头训练几乎不可能超越
    2. 我们网络A的预训练目标就是对齐到CLIP空间
    3. 冻结CLIP意味着63M参数不占训练显存梯度，大幅节省资源
    4. 只训练131K的投影层，速度快、不易过拟合
    """

    def __init__(self, cfg=RTR_CFG):
        super().__init__()
        self.cfg = cfg

        # 加载CLIP模型（只取文本编码器部分）
        # 懒加载：在第一次调用时才真正加载，避免import时占用显存
        self._clip_model = None
        self._clip_device = None

        # 可训练的投影层：CLIP 512维 → 256维
        self.proj = nn.Sequential(
            nn.Linear(512, cfg.text_proj_dim, bias=False),  # 512 → 256
            nn.LayerNorm(cfg.text_proj_dim),
        )

        # 初始化投影层：用PCA-like的初始化，保持语义方向
        # 这比随机初始化收敛更快
        self._init_proj()

    def _init_proj(self):
        """用截断正态分布初始化，scale约为1/sqrt(dim)"""
        nn.init.trunc_normal_(self.proj[0].weight, std=0.02)

    def _load_clip(self, device: torch.device):
        """懒加载CLIP模型"""
        if self._clip_model is None:
            try:
                import clip
                model, _ = clip.load(self.cfg.clip_model_name, device=device)
                model.eval()
                # 冻结所有CLIP参数
                for param in model.parameters():
                    param.requires_grad = False
                self._clip_model = model
                self._clip_device = device
                print(f"[TextTower] CLIP ({self.cfg.clip_model_name}) 加载完成")
            except ImportError:
                raise ImportError(
                    "请安装CLIP: pip install git+https://github.com/openai/CLIP.git"
                )

    def encode_text(self, text_tokens: torch.Tensor) -> torch.Tensor:
        """
        用CLIP文本编码器提取特征（冻结，不更新梯度）

        text_tokens: (B, 77) — CLIP tokenizer的输出
        返回: (B, 512) — CLIP文本特征
        """
        self._load_clip(text_tokens.device)

        with torch.no_grad():  # 不计算梯度，节省显存和时间
            # CLIP的encode_text返回的特征已经过层归一化
            feat = self._clip_model.encode_text(text_tokens).float()
        return feat

    def forward(self, text_tokens: torch.Tensor) -> torch.Tensor:
        """
        text_tokens: (B, 77) — CLIP tokenized文本
        返回: (B, 256) — L2归一化的query向量
        """
        clip_feat = self.encode_text(text_tokens)    # (B, 512)
        q = self.proj(clip_feat)                     # (B, 256)
        return F.normalize(q, dim=-1)                # (B, 256)，L2归一化


# ════════════════════════════════════════════════════════════════════════════
# 模块2: VideoAdaptationLayer — 视频特征任务适配层
# ════════════════════════════════════════════════════════════════════════════

class VideoAdaptationLayer(nn.Module):
    """
    对网络A输出的通用语义向量做任务特定的微调。

    【为什么需要这一层？】
    网络A学的是"通用语义对齐"——让DC特征向量和CLIP空间对齐。
    但检索任务需要的是"判别性表示"——让相关和不相关的GOP在向量空间里分得更开。
    这一层做这个"从通用到判别"的转换。

    【残差结构】
    输出 = 输入 + 小幅修正（而不是全新的表示）
    这保证：
    1. 训练开始时，几乎不破坏网络A建立的语义对齐（adapter初始化为0）
    2. 训练过程中，慢慢学习"在检索任务上需要放大哪些维度"

    输入：(N, 256) — N个GOP的语义向量
    输出：(N, 256) — 适配后的向量（同样维度，但更适合检索）
    """

    def __init__(self, cfg=RTR_CFG):
        super().__init__()
        dim = cfg.video_adapt_dim  # 256

        # 残差适配网络：小幅度修正，不大幅改变表示
        self.adapter = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),              # GELU比ReLU更平滑，适合fine-tuning
            nn.Linear(dim, dim),
        )

        self.norm = nn.LayerNorm(dim)

        # 关键初始化：让adapter输出初始接近0
        # 这样训练开始时这一层是恒等变换，不会破坏网络A的对齐
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        """
        v: (N, 256) — GOP语义向量
        返回: (N, 256) — 适配后的向量（L2归一化）
        """
        # 残差连接：输出 = 归一化(输入 + 小幅修正)
        v_adapted = v + self.adapter(v)   # 残差
        v_normed  = self.norm(v_adapted)  # 层归一化
        return F.normalize(v_normed, dim=-1)  # L2归一化


# ════════════════════════════════════════════════════════════════════════════
# 模块3: ScoringHead — 交互特征 + 打分
# ════════════════════════════════════════════════════════════════════════════

class ScoringHead(nn.Module):
    """
    计算每个GOP对当前query的相关性分数。

    【四路交互特征设计】
    仅用点积（v·q）太简单，只能衡量"整体方向相似"。
    我们用4路特征的拼接，捕捉更丰富的匹配模式：

    v:     GOP向量本身        → "这个片段有什么"
    q:     query向量（重复N次）→ "用户在问什么"
    v⊙q:  逐元素积            → "哪些维度同时被激活"（交集信息）
    |v-q|: 差的绝对值          → "哪些维度差异大"（对hard negative有区分力）

    这4路拼接后：256+256+256+256 = 1024维 → MLP → 1维分数

    输入：
        v: (N, 256) — N个GOP的适配向量
        q: (1, 256) 或 (N, 256) — query向量
    输出：(N,) — 每个GOP的相关性分数，范围[0,1]
    """

    def __init__(self, cfg=RTR_CFG):
        super().__init__()
        in_dim = cfg.interaction_dim  # 1024 = 4 × 256

        # 打分MLP：1024 → 256 → 64 → 1
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),   # 输出范围[0,1]
        )

    def forward(self,
                v: torch.Tensor,
                q: torch.Tensor) -> torch.Tensor:
        """
        v: (N, 256) — N个GOP向量
        q: (1, 256) 或 (B, 256) — query向量
        返回: (N,) 或 (B, N) — 相关性分数
        """
        # 将q扩展到与v相同的N个GOP
        if q.dim() == 1:
            q = q.unsqueeze(0)  # (256,) → (1, 256)

        # 广播：q从(1,256)扩展到(N,256)
        q_expand = q.expand(v.size(0), -1)  # (N, 256)

        # 四路交互特征
        interaction = torch.cat([
            v,                         # (N, 256) GOP特征
            q_expand,                  # (N, 256) Query特征
            v * q_expand,              # (N, 256) 元素积（交集信息）
            (v - q_expand).abs(),      # (N, 256) 差的绝对值（差异信息）
        ], dim=-1)                     # (N, 1024)

        scores = self.mlp(interaction)     # (N, 1)
        return scores.squeeze(-1)          # (N,)


# ════════════════════════════════════════════════════════════════════════════
# 完整的网络B：CDQALERouter
# ════════════════════════════════════════════════════════════════════════════

class CDQALERouter(nn.Module):
    """
    完整的查询自适应路由网络（网络B）。

    使用方式：
        router = CDQALERouter()

        # 训练
        scores = router(gop_vectors, text_tokens)  # (N,)

        # 推理（带Top-K选择）
        topk_indices = router.route(gop_vectors, text_tokens, K=10)
    """

    def __init__(self, cfg=RTR_CFG):
        super().__init__()
        self.cfg = cfg

        self.text_tower      = TextTower(cfg)
        self.video_adapt     = VideoAdaptationLayer(cfg)
        self.scoring_head    = ScoringHead(cfg)

        self._print_param_count()

    def _print_param_count(self):
        """打印参数量统计"""
        modules = {
            "TextTower(投影层)":   self.text_tower.proj,
            "VideoAdaptation":  self.video_adapt,
            "ScoringHead":      self.scoring_head,
        }
        total = 0
        print("\n=== 网络B (CDQALERouter) 参数统计 ===")
        for name, mod in modules.items():
            n = sum(p.numel() for p in mod.parameters())
            print(f"  {name:<22}: {n:>8,} 参数")
            total += n
        frozen = sum(p.numel() for p in self.text_tower.parameters()
                     if not p.requires_grad)
        print(f"  {'合计可训练':<22}: {total:>8,} 参数")
        print(f"  {'CLIP冻结参数':<22}: ~63,000,000 参数（不参与训练）\n")

    def forward(self,
                gop_vectors:  torch.Tensor,
                text_tokens:  torch.Tensor,
                return_embeddings: bool = False):
        """
        计算所有GOP对query的相关性分数。

        参数：
            gop_vectors:  (N, 256) — N个GOP的语义向量（来自网络A）
            text_tokens:  (1, 77) 或 (B, 77) — Tokenized文本
            return_embeddings: 是否同时返回中间向量（用于Loss计算）

        返回：
            scores: (N,) 或 (B, N) — 相关性分数

        使用示例：
            # 对单个视频的N个GOP打分
            scores = router(gop_vecs, tokens)
            print(f"最相关的GOP: {scores.argmax().item()}")
        """
        # 编码文本query
        q = self.text_tower(text_tokens)      # (B, 256) 或 (1, 256)

        # 适配GOP向量
        v = self.video_adapt(gop_vectors)     # (N, 256)

        # 计算相关性分数
        if q.size(0) == 1:
            # 单个query vs N个GOP
            scores = self.scoring_head(v, q)  # (N,)
        else:
            # B个query vs N个GOP（训练时）
            # 每个query独立处理
            scores_list = []
            for i in range(q.size(0)):
                s = self.scoring_head(v, q[i:i+1])  # (N,)
                scores_list.append(s)
            scores = torch.stack(scores_list, dim=0)  # (B, N)

        if return_embeddings:
            return scores, v, q
        return scores

    @torch.no_grad()
    def route(self,
              gop_vectors: torch.Tensor,
              text_tokens: torch.Tensor,
              K: int = 10,
              score_threshold: float = 0.3) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        推理入口：输出Top-K个GOP的索引和分数。

        参数：
            gop_vectors:     (N, 256) — 该视频所有GOP的语义向量
            text_tokens:     (1, 77) — Tokenized文本query
            K:               选取最相关的前K个GOP
            score_threshold: 低于此分数的GOP即使在Top-K内也不选

        返回：
            topk_indices: (≤K,) — 选出的GOP索引（已按分数从高到低排序）
            topk_scores:  (≤K,) — 对应的相关性分数

        使用示例：
            indices, scores = router.route(gop_vecs, tokens, K=10)
            for idx, score in zip(indices, scores):
                gop = gop_list[idx]
                print(f"GOP {idx}: {gop['start_sec']:.1f}s-{gop['end_sec']:.1f}s, "
                      f"相关性={score:.3f}")
        """
        self.eval()  # 确保BatchNorm等处于推理模式

        scores = self.forward(gop_vectors, text_tokens)  # (N,)

        # Top-K选择
        K = min(K, scores.size(0))
        topk_scores, topk_indices = scores.topk(K)

        # 过滤低分GOP
        mask = topk_scores >= score_threshold
        topk_indices = topk_indices[mask]
        topk_scores  = topk_scores[mask]

        # 确保至少返回一个结果
        if len(topk_indices) == 0:
            best_idx = scores.argmax()
            topk_indices = best_idx.unsqueeze(0)
            topk_scores  = scores[best_idx].unsqueeze(0)

        return topk_indices, topk_scores


# ════════════════════════════════════════════════════════════════════════════
# 工具函数：文本Tokenization
# ════════════════════════════════════════════════════════════════════════════

def tokenize_query(text: str, device: torch.device = None) -> torch.Tensor:
    """
    将文本query转换为CLIP可处理的token序列。

    参数：
        text:   文本字符串，如 "视频中那个人什么时候摔倒的？"
        device: 输出张量的设备

    返回：
        (1, 77) int32 tensor — CLIP的token序列

    使用示例：
        tokens = tokenize_query("视频中有几个人？")
        q = router.text_tower(tokens)
    """
    import clip
    tokens = clip.tokenize([text], truncate=True)
    if device is not None:
        tokens = tokens.to(device)
    return tokens
