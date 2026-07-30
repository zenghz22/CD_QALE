"""
inference/pipeline.py — 完整推理流水线
=======================================
这是整个 CD-QALE 系统的推理入口。

给定一个视频文件和一条文字 Query，输出：
  - 最相关的 Top-K 个视频片段（时间戳）
  - 每个片段的相关性分数
  - （可选）把这些片段送入大模型获得最终答案

推理流程：
  视频码流
    │
    ▼  Pass 1: CPU端解析（~5-12% 全量解码代价）
  MV统计 + I帧DC近似图
    │
    ▼  网络A: CDEncoder（CPU，<2ms/GOP）
  每个GOP的256维语义向量
    │
  文本Query → CLIP tokenize → TextTower → 256维query向量
    │
    ▼  网络B: ScoringHead（CPU，<1ms for N=3600 GOPs）
  每个GOP的相关性分数 s_i ∈ [0,1]
    │
    ▼  Top-K选择
  K个GOP的时间戳（送往GPU硬件解码）

运行方式：
    python inference/pipeline.py \
        --video path/to/video.mp4 \
        --query "这个人什么时候摔倒的？" \
        --topk 10
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import time
import json
import argparse
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

from config import ENC_CFG, RTR_CFG, INF_CFG
from models.network_a import CDEncoder
from models.network_b import CDQALERouter, tokenize_query
from data.bitstream_parser import extract_video_features


# ════════════════════════════════════════════════════════════════════════════
# 数据结构定义
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class GOPResult:
    """单个选出的GOP片段的信息"""
    gop_idx:    int      # 在视频中的GOP序号
    start_sec:  float    # 开始时间（秒）
    end_sec:    float    # 结束时间（秒）
    score:      float    # 相关性分数（0~1）

    def __repr__(self):
        return (f"GOP#{self.gop_idx}: "
                f"{self.start_sec:.1f}s-{self.end_sec:.1f}s "
                f"(score={self.score:.3f})")


@dataclass
class RouteResult:
    """路由结果（包含Top-K片段和计时信息）"""
    query:         str
    selected_gops: List[GOPResult]   # 按分数从高到低排序
    n_total_gops:  int               # 视频总GOP数

    # 各阶段耗时（毫秒）
    t_parse_ms:    float  # Pass 1: 码流解析
    t_encode_ms:   float  # 网络A: GOP编码
    t_route_ms:    float  # 网络B: 路由打分
    t_total_ms:    float  # 总耗时

    @property
    def decode_ratio(self) -> float:
        """实际解码帧数占总帧数的比例"""
        return len(self.selected_gops) / max(self.n_total_gops, 1)

    def summary(self) -> str:
        lines = [
            f"Query:  {self.query}",
            f"视频共 {self.n_total_gops} 个GOP，选出 {len(self.selected_gops)} 个 "
            f"（解码比例: {self.decode_ratio:.1%}）",
            "选中的片段:",
        ]
        for r in self.selected_gops:
            lines.append(f"  {r}")
        lines.append(
            f"耗时: 解析={self.t_parse_ms:.1f}ms  编码={self.t_encode_ms:.1f}ms  "
            f"路由={self.t_route_ms:.1f}ms  总计={self.t_total_ms:.1f}ms"
        )
        return "\n".join(lines)


# ════════════════════════════════════════════════════════════════════════════
# 核心推理流水线
# ════════════════════════════════════════════════════════════════════════════

class CDQALEPipeline:
    """
    CD-QALE 完整推理流水线。

    使用方式：
        # 初始化（加载模型，只需一次）
        pipeline = CDQALEPipeline(checkpoint_path="checkpoints/router_best.pt")

        # 推理（可重复调用，毫秒级响应）
        result = pipeline.route(
            video_path="video.mp4",
            query="这个人什么时候摔倒的？",
            top_k=10,
        )
        print(result.summary())

        # 获取选中片段的时间戳
        timestamps = [(r.start_sec, r.end_sec) for r in result.selected_gops]
    """

    def __init__(self,
                 checkpoint_path: str,
                 device: str = "cpu",   # 推理默认在CPU（边缘设备）
                 use_feature_cache: bool = True):
        """
        初始化流水线。

        参数：
            checkpoint_path:   训练好的模型检查点路径
            device:           推理设备（"cpu" 或 "cuda"）
            use_feature_cache: 是否缓存视频的GOP特征（避免重复解析）
        """
        self.device = torch.device(device)
        self.use_cache = use_feature_cache
        self._feature_cache: Dict[str, List[Dict]] = {}  # video_path → gop features
        self._vector_cache:  Dict[str, torch.Tensor] = {}  # video_path → gop vectors

        print(f"[Pipeline] 初始化推理流水线（设备: {device}）")
        self._load_models(checkpoint_path)

    def _load_models(self, checkpoint_path: str):
        """加载网络A和网络B"""
        print(f"[Pipeline] 加载检查点: {checkpoint_path}")

        self.encoder = CDEncoder(ENC_CFG)
        self.router  = CDQALERouter(RTR_CFG)

        if os.path.exists(checkpoint_path):
            ckpt = torch.load(checkpoint_path,
                              map_location=self.device,
                              weights_only=True)

            self.encoder.load_state_dict(ckpt["encoder_state"])
            
            # TextTower lazily attaches OpenAI CLIP at the first text encoding.
            # Checkpoints saved after that point contain the frozen CLIP weights
            # under ``text_tower._clip_model.*``.  A newly created TextTower has
            # no such child module yet, so those keys must not be restored here:
            # _load_clip() will load the configured frozen CLIP model instead.
            # Keep strict loading for every trainable router weight, so a genuine
            # architecture/checkpoint mismatch is still reported to the user.
            router_state = {
                key: value
                for key, value in ckpt["router_state"].items()
                if not key.startswith("text_tower._clip_model.")
            }
            skipped_clip_keys = len(ckpt["router_state"]) - len(router_state)
            self.router.load_state_dict(router_state, strict=True)
            if skipped_clip_keys:
                print(
                    f"[Pipeline] 跳过 {skipped_clip_keys} 个冻结 CLIP 权重；"
                    "将在首次文本编码时按当前配置懒加载。"
                )
            print(f"[Pipeline] ✓ 模型加载成功")
        else:
            print(f"[Pipeline] ⚠ 未找到检查点，使用随机初始化权重（仅用于测试）")

        self.encoder.eval()
        self.router.eval()
        self.encoder.to(self.device)
        self.router.to(self.device)

    def _parse_video(self, video_path: str) -> List[Dict]:
        """
        Pass 1: 从视频码流提取GOP特征。

        使用缓存避免对同一视频重复解析。
        对于在线问答场景（同一视频多次提问），缓存效果显著。
        """
        if self.use_cache and video_path in self._feature_cache:
            return self._feature_cache[video_path]

        gop_features = extract_video_features(video_path, verbose=False)

        if self.use_cache:
            self._feature_cache[video_path] = gop_features

        return gop_features

    @torch.no_grad()
    def _encode_gops(self, gop_features: List[Dict],
                     video_path: str) -> torch.Tensor:
        """
        网络A: 将所有GOP特征编码为256维语义向量。

        使用缓存：同一视频的GOP向量在首次问答后就缓存，
        后续所有问题都复用（GOP向量不依赖query）。
        """
        cache_key = video_path
        if self.use_cache and cache_key in self._vector_cache:
            return self._vector_cache[cache_key]

        N = len(gop_features)
        gop_vectors = []

        for i in range(N):
            # 构建时序窗口（前一个、当前、后一个GOP）
            prev_i = max(0, i - 1)
            next_i = min(N - 1, i + 1)
            window = [prev_i, i, next_i]

            # 准备3个GOP的特征
            dc_window  = np.stack([gop_features[j]["dc_thumbnail"] for j in window])
            mv_s_window = np.stack([gop_features[j]["mv_stats"] for j in window])
            mv_f_window = np.stack([gop_features[j]["mv_field"] for j in window])

            dc_t  = torch.tensor(dc_window,   dtype=torch.float32).unsqueeze(0).to(self.device)
            mv_s_t = torch.tensor(mv_s_window, dtype=torch.float32).unsqueeze(0).to(self.device)
            mv_f_t = torch.tensor(mv_f_window, dtype=torch.float32).unsqueeze(0).to(self.device)

            # 网络A前向传播
            e = self.encoder(dc_t, mv_s_t, mv_f_t)  # (1, 256)
            gop_vectors.append(e)

        gop_vecs = torch.cat(gop_vectors, dim=0)  # (N, 256)

        if self.use_cache:
            self._vector_cache[cache_key] = gop_vecs

        return gop_vecs

    @torch.no_grad()
    def route(self,
              video_path: str,
              query:      str,
              top_k:      int = 10,
              score_threshold: float = 0.3) -> RouteResult:
        """
        【主推理入口】给定视频和查询，返回最相关的Top-K GOP片段。

        参数：
            video_path:       视频文件路径
            query:            文本查询（自然语言）
            top_k:            选取最相关的前K个片段
            score_threshold:  低于此分数不选（即使在Top-K内）

        返回：
            RouteResult — 包含选中片段和计时信息

        使用示例：
            result = pipeline.route("video.mp4", "谁在15秒时出现了？", top_k=5)
            for gop in result.selected_gops:
                print(f"{gop.start_sec:.1f}s - {gop.end_sec:.1f}s (分数: {gop.score:.3f})")
        """
        t_start = time.perf_counter()

        # ── Pass 1: 码流解析 ─────────────────────────────────────────────────
        t0 = time.perf_counter()
        gop_features = self._parse_video(video_path)
        t_parse = (time.perf_counter() - t0) * 1000  # ms

        N = len(gop_features)
        if N == 0:
            raise ValueError(f"无法从视频提取GOP特征: {video_path}")

        # ── 网络A: GOP编码 ────────────────────────────────────────────────────
        t0 = time.perf_counter()
        gop_vectors = self._encode_gops(gop_features, video_path)  # (N, 256)
        t_encode = (time.perf_counter() - t0) * 1000  # ms

        # ── 网络B: 路由打分 ───────────────────────────────────────────────────
        t0 = time.perf_counter()

        # Tokenize 查询文本
        q_tokens = tokenize_query(query, device=self.device)  # (1, 77)

        # 计算每个GOP的相关性分数
        topk_indices, topk_scores = self.router.route(
            gop_vectors, q_tokens,
            K=top_k,
            score_threshold=score_threshold,
        )  # (≤K,), (≤K,)

        t_route = (time.perf_counter() - t0) * 1000  # ms
        t_total = (time.perf_counter() - t_start) * 1000  # ms

        # ── 整理结果 ──────────────────────────────────────────────────────────
        selected_gops = []
        for idx, score in zip(topk_indices.tolist(), topk_scores.tolist()):
            gf = gop_features[idx]
            selected_gops.append(GOPResult(
                gop_idx=idx,
                start_sec=float(gf["start_sec"]),
                end_sec=float(gf["end_sec"]),
                score=float(score),
            ))

        # 按分数从高到低排序
        selected_gops.sort(key=lambda x: x.score, reverse=True)

        return RouteResult(
            query=query,
            selected_gops=selected_gops,
            n_total_gops=N,
            t_parse_ms=t_parse,
            t_encode_ms=t_encode,
            t_route_ms=t_route,
            t_total_ms=t_total,
        )

    def route_batch(self,
                    video_path: str,
                    queries:    List[str],
                    top_k:      int = 10) -> List[RouteResult]:
        """
        对同一视频的多个查询批量路由。

        由于GOP向量只计算一次（缓存复用），
        多个查询几乎只需要路由打分的时间（<1ms/query）。

        这是多轮对话场景的高效接口。
        """
        results = []
        for query in queries:
            result = self.route(video_path, query, top_k)
            results.append(result)
        return results

    def clear_cache(self, video_path: Optional[str] = None):
        """清理特征缓存（释放内存）"""
        if video_path:
            self._feature_cache.pop(video_path, None)
            self._vector_cache.pop(video_path, None)
        else:
            self._feature_cache.clear()
            self._vector_cache.clear()
        print("[Pipeline] 缓存已清理")


# ════════════════════════════════════════════════════════════════════════════
# 与下游 VLM 的集成接口
# ════════════════════════════════════════════════════════════════════════════

def extract_selected_frames(video_path: str,
                             selected_gops: List[GOPResult],
                             fps_sample: float = 2.0,
                             max_frames: int = 16) -> List[np.ndarray]:
    """
    Pass 3: 对选中的GOP进行硬件解码，提取RGB帧。

    只对选中的GOP进行解码，其余GOP完全跳过。

    参数：
        video_path:    视频文件路径
        selected_gops: 路由结果中选中的GOP列表
        fps_sample:    每个GOP内的采样帧率（fps）
        max_frames:    最大帧数上限

    返回：
        List[np.ndarray] — 各帧的RGB图像，shape=(H, W, 3)
    """
    import cv2

    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []

    for gop in selected_gops:
        start_frame = int(gop.start_sec * video_fps)
        end_frame   = int(gop.end_sec   * video_fps)

        # 在此GOP内均匀采样
        n_sample = max(1, int((gop.end_sec - gop.start_sec) * fps_sample))
        sample_frames = np.linspace(start_frame, end_frame - 1,
                                    n_sample, dtype=int)

        for frame_idx in sample_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ret, frame = cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)

        if len(frames) >= max_frames:
            break

    cap.release()
    return frames[:max_frames]


def insert_skip_tokens(selected_gops: List[GOPResult],
                        total_duration: float) -> List[Dict]:
    """
    生成LLM的输入序列描述，包含[SEG_SKIP]占位符。

    对于未选中的时间段，插入[SEG_SKIP: t1-t2]描述。
    这样LLM知道"这段时间存在但被省略了"。

    返回：
        List[Dict]，每个元素是:
            {"type": "video", "start": t1, "end": t2}   — 选中的视频片段
            {"type": "skip",  "start": t1, "end": t2}   — 跳过的时间段

    示例输出：
        [
            {"type": "skip",  "start": 0.0,  "end": 5.0},
            {"type": "video", "start": 5.0,  "end": 7.0},
            {"type": "skip",  "start": 7.0,  "end": 14.0},
            {"type": "video", "start": 14.0, "end": 16.0},
            {"type": "skip",  "start": 16.0, "end": 60.0},
        ]
    """
    # 将选中的GOP按时间排序
    sorted_gops = sorted(selected_gops, key=lambda x: x.start_sec)

    sequence = []
    current_time = 0.0

    for gop in sorted_gops:
        # 在当前GOP之前是否有跳过的时间段
        if gop.start_sec > current_time + 0.1:  # 0.1秒的容差
            sequence.append({
                "type":  "skip",
                "start": current_time,
                "end":   gop.start_sec,
                "text":  f"[SEG_SKIP: {current_time:.1f}s-{gop.start_sec:.1f}s]",
            })

        sequence.append({
            "type":  "video",
            "start": gop.start_sec,
            "end":   gop.end_sec,
            "score": gop.score,
        })
        current_time = gop.end_sec

    # 视频末尾的跳过段
    if current_time < total_duration - 0.1:
        sequence.append({
            "type":  "skip",
            "start": current_time,
            "end":   total_duration,
            "text":  f"[SEG_SKIP: {current_time:.1f}s-{total_duration:.1f}s]",
        })

    return sequence


# ════════════════════════════════════════════════════════════════════════════
# 命令行接口
# ════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="CD-QALE 视频推理流水线",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例：
  python inference/pipeline.py \\
      --video data/test_video.mp4 \\
      --query "视频中第一次出现的车牌号是什么？" \\
      --topk 8 \\
      --checkpoint checkpoints/router_best.pt

  # 多问题模式
  python inference/pipeline.py \\
      --video data/test_video.mp4 \\
      --queries "questions.txt" \\
      --topk 10
        """
    )
    parser.add_argument("--video",      required=True,  help="视频文件路径")
    parser.add_argument("--query",      default="",     help="单条查询文本")
    parser.add_argument("--queries",    default="",     help="多条查询的文本文件（每行一条）")
    parser.add_argument("--topk",       type=int, default=INF_CFG.top_k, help="选取的GOP数量")
    parser.add_argument("--threshold",  type=float, default=INF_CFG.score_threshold,
                        help="相关性分数阈值")
    parser.add_argument("--checkpoint", default="checkpoints/router_best.pt",
                        help="模型检查点路径")
    parser.add_argument("--device",     default="cpu", help="推理设备（cpu/cuda）")
    parser.add_argument("--output",     default="",    help="结果输出JSON文件路径")
    args = parser.parse_args()

    # 检查视频文件
    if not os.path.exists(args.video):
        print(f"错误：视频文件不存在: {args.video}")
        return

    # 收集查询
    queries = []
    if args.query:
        queries.append(args.query)
    if args.queries and os.path.exists(args.queries):
        with open(args.queries, 'r', encoding='utf-8') as f:
            queries.extend([line.strip() for line in f if line.strip()])
    if not queries:
        queries = ["视频中发生了什么？"]  # 默认查询

    # 初始化流水线
    pipeline = CDQALEPipeline(
        checkpoint_path=args.checkpoint,
        device=args.device,
    )

    # 执行推理
    print(f"\n视频: {args.video}")
    print(f"查询数量: {len(queries)}")
    print("=" * 60)

    all_results = []
    for query in queries:
        print(f"\nQuery: {query}")
        result = pipeline.route(
            args.video, query,
            top_k=args.topk,
            score_threshold=args.threshold,
        )
        print(result.summary())
        all_results.append({
            "query":          result.query,
            "selected_gops":  [
                {
                    "gop_idx":   r.gop_idx,
                    "start_sec": r.start_sec,
                    "end_sec":   r.end_sec,
                    "score":     r.score,
                }
                for r in result.selected_gops
            ],
            "n_total_gops":   result.n_total_gops,
            "decode_ratio":   result.decode_ratio,
            "timing_ms": {
                "parse":  result.t_parse_ms,
                "encode": result.t_encode_ms,
                "route":  result.t_route_ms,
                "total":  result.t_total_ms,
            },
        })

    # 保存结果
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        print(f"\n结果已保存到: {args.output}")

    print("\n" + "=" * 60)
    print("推理完成！")
    if len(all_results) > 1:
        avg_decode_ratio = np.mean([r["decode_ratio"] for r in all_results])
        avg_total_ms     = np.mean([r["timing_ms"]["total"] for r in all_results])
        print(f"平均解码比例: {avg_decode_ratio:.1%}（相比全量解码节省 {1-avg_decode_ratio:.1%}）")
        print(f"平均响应时间: {avg_total_ms:.1f}ms")


if __name__ == "__main__":
    main()
