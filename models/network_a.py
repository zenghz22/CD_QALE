"""
models/network_a.py — 网络A：压缩域语义编码器（CD-Encoder）
=============================================================
把从码流提取的原始信号（DC系数图 + 运动矢量）
编码为每个GOP的256维语义向量。

整体结构：
  I帧缩略图 (3,32,18) → DCConvEncoder   → 128维
  MV统计特征 (21,)    ─┐
  MV场地图 (2,16,9)  ─┴→ MVEncoder       → 81维
                          ↓
                   GOPFusion (门控)       → 256维  ← 单个GOP向量
                          ↓
               TemporalAggregator         → 256维  ← clip级语义向量
                    (3个相邻GOP)
                          ↓
                    e_i ∈ ℝ^256           → 送往网络B

新手提示：
  - "Module" 是 PyTorch 神经网络的基本构件
  - forward() 方法定义了数据如何流过这个模块
  - BatchNorm2d 在训练时统计均值/方差，推理时使用固定统计量（更快）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import ENC_CFG


# ════════════════════════════════════════════════════════════════════════════
# 模块1: DCConvEncoder — 处理I帧低分辨率缩略图
# ════════════════════════════════════════════════════════════════════════════

class DCConvEncoder(nn.Module):
    """
    处理 I 帧低分辨率近似图像，输出128维视觉语义特征。

    输入：(B, 3, 18, 32) — B个样本，3通道(Y/Cb/Cr)，高18像素，宽32像素
    输出：(B, 128)

    为什么用卷积而不是MLP（全连接）？
    - 图像有空间结构，相邻像素之间有关系
    - 卷积可以捕捉局部空间模式（边缘、区域颜色分布）
    - 比同参数量的MLP效果好很多

    为什么用BatchNorm而不是LayerNorm？
    - 推理时BatchNorm是固定的仿射变换（y = γx + β），CPU计算极快
    - LayerNorm每个样本都要计算统计量，对小batch推理慢
    """

    def __init__(self, cfg=ENC_CFG):
        super().__init__()
        # 输入图像尺寸
        in_c = cfg.dc_channels          # 3 (Y + Cb + Cr)
        c1, c2, c3 = cfg.dc_conv_channels  # [32, 64, 128]

        self.backbone = nn.Sequential(
            # Block 1: 32×18 → 32×18，提取低层特征（边缘、颜色）
            nn.Conv2d(in_c, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),

            # Block 2: 32×18 → 16×9，stride=2下采样，提取中层特征
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),

            # Block 3: 16×9 → 8×5，继续下采样，提取高层语义
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),

            # Global Average Pooling: 8×5 → 1×1
            # 无论输入尺寸如何都能工作（兼容不同分辨率的视频）
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),  # (B, 128, 1, 1) → (B, 128)
        )

        # 最终投影层：128 → 128（加一个LayerNorm帮助稳定训练）
        self.proj = nn.Sequential(
            nn.Linear(c3, cfg.dc_out_dim),
            nn.LayerNorm(cfg.dc_out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, 3, 18, 32) float32，值域 [0, 1]
        返回: (B, 128) float32
        """
        feat = self.backbone(x)    # (B, 128)
        return self.proj(feat)     # (B, 128)


# ════════════════════════════════════════════════════════════════════════════
# 模块2: MVEncoder — 处理运动矢量信息
# ════════════════════════════════════════════════════════════════════════════

class MVEncoder(nn.Module):
    """
    处理运动矢量信息，输出81维运动语义特征。

    输入：
      mv_stats: (B, 21) — 手工统计特征（均值、方差、方向直方图等）
      mv_field: (B, 2, 16, 9) — 空间运动场地图（dx和dy两通道）

    输出：(B, 81) — 21(手工) + 60(CNN学习)

    为什么同时用手工特征和CNN学习特征？
    - 手工特征（均值、方差等）数值稳定，训练初期快速收敛
    - CNN特征捕捉运动的空间分布（哪些区域在动？运动模式如何？）
    - 两者互补：手工特征提供"运动多激烈"，CNN提供"运动在哪里"
    """

    def __init__(self, cfg=ENC_CFG):
        super().__init__()

        # 运动场的空间结构编码（极小CNN，~15K参数）
        self.field_cnn = nn.Sequential(
            # (B, 2, 16, 9) → (B, 16, 16, 9)
            nn.Conv2d(cfg.mv_field_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            # (B, 16, 16, 9) → (B, 32, 8, 5)
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),

            # 全局池化 → (B, 32, 2, 2)
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),           # (B, 32×4) = (B, 128)

            nn.Linear(128, cfg.mv_learned_dim),   # 128 → 60
            nn.LayerNorm(cfg.mv_learned_dim),
        )

        # 手工特征的轻量归一化（不改变维度，只做归一化）
        self.stats_norm = nn.LayerNorm(cfg.mv_stats_dim)

    def forward(self,
                mv_stats: torch.Tensor,
                mv_field: torch.Tensor) -> torch.Tensor:
        """
        mv_stats: (B, 21)
        mv_field: (B, 2, 16, 9)
        返回: (B, 81)
        """
        # 归一化手工统计特征
        stats_feat = self.stats_norm(mv_stats)           # (B, 21)

        # CNN提取空间运动特征
        field_feat = self.field_cnn(mv_field)             # (B, 60)

        # 拼接两路特征
        return torch.cat([stats_feat, field_feat], dim=-1)  # (B, 81)


# ════════════════════════════════════════════════════════════════════════════
# 模块3: GOPFusion — 融合视觉和运动特征
# ════════════════════════════════════════════════════════════════════════════

class GOPFusion(nn.Module):
    """
    融合单个GOP的视觉特征（DC）和运动特征（MV），输出256维GOP表示。

    【核心设计：门控机制】
    用DC特征来控制MV特征的权重，解决"静止场景MV噪声大"的问题。

    直觉举例：
    - 一段静止的风景视频：DC特征稳定，MV应该权重低（MV可能是摄像机噪声）
    - 一段激烈的体育比赛：DC特征变化大，MV权重高（MV反映真实运动）

    门控机制让网络自动学会这个权重调整，而不是手工规定。

    输入：
      dc_feat: (B, 128)
      mv_feat: (B, 81)
    输出：(B, 256)
    """

    def __init__(self, cfg=ENC_CFG):
        super().__init__()

        # 门控网络：从DC特征生成对MV特征每一维的权重（0~1之间）
        # 128 → 81，Sigmoid保证输出在[0,1]
        self.gate = nn.Sequential(
            nn.Linear(cfg.dc_out_dim, cfg.mv_out_dim),
            nn.Sigmoid(),   # 输出范围 [0,1]，可以理解为"每个MV维度有多重要"
        )

        # 最终融合投影：(128 + 81) → 256
        self.proj = nn.Sequential(
            nn.Linear(cfg.dc_out_dim + cfg.mv_out_dim, cfg.fusion_out_dim),
            nn.LayerNorm(cfg.fusion_out_dim),
            nn.GELU(),   # 比ReLU更平滑的激活函数，对深层网络更稳定
        )

        # 初始化门控网络权重接近0.5（初始不偏向任何一侧）
        nn.init.constant_(self.gate[0].bias, 0.0)

    def forward(self,
                dc_feat: torch.Tensor,
                mv_feat: torch.Tensor) -> torch.Tensor:
        """
        dc_feat: (B, 128) — 视觉特征（来自DCConvEncoder）
        mv_feat: (B, 81)  — 运动特征（来自MVEncoder）
        返回: (B, 256)
        """
        # 生成门控权重：DC特征 → 每个MV维度的权重
        gate_weights = self.gate(dc_feat)       # (B, 81)，每个值∈[0,1]

        # 门控MV特征：逐元素相乘
        mv_gated = mv_feat * gate_weights       # (B, 81)

        # 拼接并投影
        fused = torch.cat([dc_feat, mv_gated], dim=-1)  # (B, 209)
        return self.proj(fused)                          # (B, 256)


# ════════════════════════════════════════════════════════════════════════════
# 模块4: TemporalAggregator — 时序聚合
# ════════════════════════════════════════════════════════════════════════════

class TemporalAggregator(nn.Module):
    """
    将连续3个GOP的特征聚合为一个clip级别的语义向量。

    为什么需要3个GOP而不是单个GOP？
    - 动作的开始、高峰、结束在时序上是连续的
    - 单看一个GOP可能只看到"高峰"，上下文信息不足
    - 3个GOP覆盖约2-6秒，足以捕捉一个完整的视觉事件

    为什么用Self-Attention而不是简单的均值？
    - 均值给3个GOP相同权重，但"高峰GOP"应该权重更大
    - Self-Attention让网络学会"3个GOP中哪个最重要"
    - 3个位置的Attention计算量极小（3×3的注意力矩阵）

    输入：(B, 3, 256) — B个样本，3个GOP，每个256维
    输出：(B, 256)    — 聚合后的clip级语义向量
    """

    def __init__(self, cfg=ENC_CFG):
        super().__init__()
        dim = cfg.fusion_out_dim  # 256

        # 多头自注意力（4个头，每个头64维）
        # batch_first=True 表示输入格式是 (B, seq_len, dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=cfg.temporal_heads,  # 4
            batch_first=True,
            dropout=0.0,
        )

        # 残差归一化
        self.norm = nn.LayerNorm(dim)

        # 可学习的位置编码（只有3个位置，直接用Embedding）
        # 让网络区分"前一个GOP"、"当前GOP"、"后一个GOP"
        self.pos_emb = nn.Embedding(cfg.temporal_window, dim)  # 3 × 256

    def forward(self, gop_feats: torch.Tensor) -> torch.Tensor:
        """
        gop_feats: (B, 3, 256) — 3个连续GOP的特征
        返回: (B, 256)
        """
        B, T, D = gop_feats.shape

        # 添加位置编码
        positions = torch.arange(T, device=gop_feats.device)  # [0, 1, 2]
        pos_enc = self.pos_emb(positions)   # (3, 256)
        x = gop_feats + pos_enc             # (B, 3, 256)，广播机制自动扩展

        # Self-Attention
        x_attn, _ = self.attn(x, x, x)     # (B, 3, 256)

        # 残差连接 + 归一化
        x = self.norm(x + x_attn)          # (B, 3, 256)

        # 在时序维度上做均值池化得到最终向量
        return x.mean(dim=1)               # (B, 256)


# ════════════════════════════════════════════════════════════════════════════
# 模块5: AlignmentHead — 对齐投影头（仅训练用）
# ════════════════════════════════════════════════════════════════════════════

class VisualAlignmentHead(nn.Module):
    """
    将256维的GOP向量投影到512维CLIP空间，用于预训练对齐。

    重要：这个模块只在预训练阶段使用，推理时完全丢弃。
    训练完成后，网络A只保留 CDEncoder 的 256维输出。

    类比：
    - 这就像一个"翻译接口"，帮助我们在训练时把
      "压缩域语义" 和 "CLIP语义" 对齐
    - 对齐完成后翻译接口就不需要了，两种语义已经在同一个空间
    """

    def __init__(self, cfg=ENC_CFG):
        super().__init__()
        self.visual_proj = nn.Linear(cfg.final_dim, cfg.clip_dim)   # 256→512
        self.motion_proj = nn.Linear(cfg.final_dim, cfg.clip_dim)   # 256→512

    def forward_visual(self, x: torch.Tensor) -> torch.Tensor:
        """用于阶段1：视觉-CLIP对齐"""
        return F.normalize(self.visual_proj(x), dim=-1)  # (B, 512)，L2归一化

    def forward_motion(self, x: torch.Tensor) -> torch.Tensor:
        """用于阶段2：运动-ΔCLIP对齐"""
        return F.normalize(self.motion_proj(x), dim=-1)   # (B, 512)


# ════════════════════════════════════════════════════════════════════════════
# 完整的网络A：CDEncoder
# ════════════════════════════════════════════════════════════════════════════

class CDEncoder(nn.Module):
    """
    完整的压缩域编码器（网络A）。

    整合了上面所有模块，提供统一的调用接口。

    使用方式：
        encoder = CDEncoder()

        # 推理（提取GOP语义向量）
        e = encoder(dc_imgs, mv_stats, mv_fields)  # (B, 256)

        # 预训练（还需要对齐投影）
        e, v_proj, m_proj = encoder(dc_imgs, mv_stats, mv_fields,
                                     return_projections=True)
    """

    def __init__(self, cfg=ENC_CFG):
        super().__init__()
        self.cfg = cfg

        # 各个子模块
        self.dc_encoder   = DCConvEncoder(cfg)
        self.mv_encoder   = MVEncoder(cfg)
        self.gop_fusion   = GOPFusion(cfg)
        self.temporal_agg = TemporalAggregator(cfg)

        # 对齐头（训练时用，推理时可以detach或不使用）
        self.align_head = VisualAlignmentHead(cfg)

        # 打印参数量
        self._print_param_count()

    def _print_param_count(self):
        """打印各模块的参数量，方便调试"""
        modules = {
            "DCConvEncoder":      self.dc_encoder,
            "MVEncoder":          self.mv_encoder,
            "GOPFusion":          self.gop_fusion,
            "TemporalAggregator": self.temporal_agg,
            "AlignmentHead":      self.align_head,
        }
        total = 0
        print("\n=== 网络A (CDEncoder) 参数统计 ===")
        for name, mod in modules.items():
            n = sum(p.numel() for p in mod.parameters())
            print(f"  {name:<22}: {n:>8,} 参数")
            total += n
        print(f"  {'合计':<22}: {total:>8,} 参数\n")

    def encode_single_gop(self,
                          dc_img: torch.Tensor,
                          mv_stats: torch.Tensor,
                          mv_field: torch.Tensor) -> torch.Tensor:
        """
        编码单个GOP（不做时序聚合）。

        dc_img:   (B, 3, 18, 32)
        mv_stats: (B, 21)
        mv_field: (B, 2, 16, 9)
        返回:     (B, 256)
        """
        dc_feat = self.dc_encoder(dc_img)              # (B, 128)
        mv_feat = self.mv_encoder(mv_stats, mv_field)  # (B, 81)
        gop_vec = self.gop_fusion(dc_feat, mv_feat)    # (B, 256)
        return gop_vec

    def forward(self,
                dc_imgs:   torch.Tensor,
                mv_stats:  torch.Tensor,
                mv_fields: torch.Tensor,
                return_projections: bool = False):
        """
        处理3个连续GOP，输出clip级语义向量。

        参数：
            dc_imgs:   (B, 3, 3, 18, 32)  — B个样本，每个3个GOP，每GOP一张DC图
            mv_stats:  (B, 3, 21)          — 每个GOP的MV统计特征
            mv_fields: (B, 3, 2, 16, 9)   — 每个GOP的MV场地图
            return_projections: 是否同时返回对齐投影（预训练时使用）

        返回：
            e:       (B, 256) — clip级语义向量（主要输出）
            v_proj:  (B, 512) — 视觉对齐投影（仅当return_projections=True）
            m_proj:  (B, 512) — 运动对齐投影（仅当return_projections=True）
        """
        B, T = dc_imgs.shape[:2]  # B=批大小, T=3（时序窗口）

        # 对每个GOP独立编码（并行处理，不循环）
        # 将时序维度和批维度合并以实现并行计算
        dc_flat  = dc_imgs.view(B * T, *dc_imgs.shape[2:])    # (B*3, 3, 18, 32)
        mvs_flat = mv_stats.view(B * T, *mv_stats.shape[2:])  # (B*3, 21)
        mvf_flat = mv_fields.view(B * T, *mv_fields.shape[2:])# (B*3, 2, 16, 9)

        # 编码所有GOP
        gop_vecs = self.encode_single_gop(dc_flat, mvs_flat, mvf_flat)
        # (B*3, 256)

        # 恢复时序维度
        gop_vecs = gop_vecs.view(B, T, -1)   # (B, 3, 256)

        # 时序聚合
        e = self.temporal_agg(gop_vecs)       # (B, 256)

        if not return_projections:
            return e

        # 预训练阶段：额外返回对齐投影
        v_proj = self.align_head.forward_visual(e)   # (B, 512)
        m_proj = self.align_head.forward_motion(e)   # (B, 512)
        return e, v_proj, m_proj

    def get_trainable_params(self, phase: str = "all"):
        """
        返回指定训练阶段的可训练参数。

        phase:
            "all":    所有参数
            "no_temporal": 冻结TemporalAggregator（阶段3前期）
            "core":   只有DC和MV编码器（不含对齐头）
        """
        if phase == "all":
            return list(self.parameters())
        elif phase == "no_temporal":
            # 冻结时序聚合器，只训练其他部分
            params = []
            for name, param in self.named_parameters():
                if "temporal_agg" not in name:
                    params.append(param)
            return params
        elif phase == "core":
            params = []
            for name, param in self.named_parameters():
                if "align_head" not in name:
                    params.append(param)
            return params
        else:
            raise ValueError(f"未知的训练阶段: {phase}")
