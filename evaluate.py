"""
evaluate.py — 完整评估脚本
============================
衡量 CD-QALE 系统的性能，包含三类指标：

  1. 路由指标（Routing Metrics）
     - Recall@K%：Top-K% GOP中包含Oracle帧的比例
     - NDCG@K：考虑排序位置的质量（排得越靠前越好）
     - Precision@K%：选出的GOP中真正相关的比例

  2. 端到端准确率（E2E Accuracy）
     - 只用选中的Top-K GOP喂给VLM，准确率与全量帧的差距

  3. 效率指标（Efficiency Metrics）
     - 解码帧数节省比例
     - 推理延迟（各阶段分解）

运行方式：
    # 评估路由质量（不需要VLM）
    python evaluate.py --mode routing --checkpoint checkpoints/router_best.pt

    # 评估端到端准确率（需要VLM，时间较长）
    python evaluate.py --mode e2e --checkpoint checkpoints/router_best.pt
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
import json
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm
from collections import defaultdict

from config import ENC_CFG, RTR_CFG, TRN_CFG
from models.network_a import CDEncoder
from models.network_b import CDQALERouter, tokenize_query
from data.dataset import make_router_loader, load_gop_features
from inference.pipeline import CDQALEPipeline


# ════════════════════════════════════════════════════════════════════════════
# 路由质量评估
# ════════════════════════════════════════════════════════════════════════════

def compute_recall_at_k(pred_scores: np.ndarray,
                         pos_mask:    np.ndarray,
                         k_ratio:     float) -> float:
    """
    计算 Recall@K%。

    定义：选出分数最高的 K%个 GOP，这些 GOP 中包含多少比例的 Oracle GOP？

    参数：
        pred_scores: (N,) — 每个GOP的预测分数
        pos_mask:    (N,) bool — 哪些GOP是Oracle正样本
        k_ratio:     K 的比例，如 0.1 表示 Top-10%

    返回：Recall 值（0~1）
    """
    N = len(pred_scores)
    n_pos = pos_mask.sum()
    if n_pos == 0:
        return 1.0  # 没有正样本，定义Recall为1

    K = max(1, int(N * k_ratio))
    topk_indices = np.argsort(pred_scores)[-K:]  # 分数最高的K个索引
    hit = pos_mask[topk_indices].sum()
    return float(hit) / float(n_pos)


def compute_ndcg_at_k(pred_scores: np.ndarray,
                       soft_labels: np.ndarray,
                       k_ratio:     float) -> float:
    """
    计算 NDCG@K%（归一化折扣累积增益）。

    比 Recall@K 更精细：排得越靠前的正样本贡献越大。

    DCG@K = Σ_{i=1}^{K} rel_i / log2(i+1)
    NDCG@K = DCG@K / IDCG@K
    其中 IDCG 是理想排序（所有正样本都排在前面）下的 DCG。

    参数：
        pred_scores: (N,) — 预测分数（用于确定排序）
        soft_labels: (N,) — 每个GOP的真实重要性分数（非0/1，而是连续值）
        k_ratio:     K 的比例
    """
    N = len(pred_scores)
    K = max(1, int(N * k_ratio))

    # 按预测分数从高到低排序
    sorted_indices = np.argsort(pred_scores)[::-1]
    sorted_relevance = soft_labels[sorted_indices[:K]]

    # DCG@K：带折扣的累积增益
    discounts = 1.0 / np.log2(np.arange(2, K + 2))  # 1/log2(2), 1/log2(3), ...
    dcg = (sorted_relevance * discounts).sum()

    # IDCG@K：理想排序下的DCG（按真实标签从高到低排）
    ideal_relevance = np.sort(soft_labels)[::-1][:K]
    idcg = (ideal_relevance * discounts).sum()

    if idcg < 1e-10:
        return 1.0
    return float(dcg / idcg)


def compute_precision_at_k(pred_scores: np.ndarray,
                            pos_mask:    np.ndarray,
                            k_ratio:     float) -> float:
    """
    计算 Precision@K%。

    定义：选出的 Top-K% GOP 中，有多少比例是 Oracle 正样本？

    衡量"选出来的是否精准"（Recall衡量"是否全找到了"）。
    """
    N = len(pred_scores)
    K = max(1, int(N * k_ratio))
    topk_indices = np.argsort(pred_scores)[-K:]
    hit = pos_mask[topk_indices].sum()
    return float(hit) / K


# ════════════════════════════════════════════════════════════════════════════
# 问题类型分类器（用于分组评估）
# ════════════════════════════════════════════════════════════════════════════

QUESTION_TYPE_KEYWORDS = {
    "action":  ["什么时候", "何时", "when", "时刻", "发生了什么", "动作", "怎么做"],
    "object":  ["什么东西", "是什么", "有什么", "什么物品", "what is", "what are"],
    "count":   ["几个", "多少", "数量", "how many", "count"],
    "global":  ["整个", "整体", "主要", "概括", "总结", "overall", "summary"],
}


def classify_question(query: str) -> str:
    """简单的规则分类器，将问题归为4类之一"""
    query_lower = query.lower()
    for q_type, keywords in QUESTION_TYPE_KEYWORDS.items():
        if any(kw in query_lower for kw in keywords):
            return q_type
    return "other"


# ════════════════════════════════════════════════════════════════════════════
# 完整路由评估
# ════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate_routing(encoder:    CDEncoder,
                      router:    CDQALERouter,
                      oracle_file: str,
                      feat_root:  str,
                      device:    str,
                      split:     str = "val",
                      k_ratios:  List[float] = [0.1, 0.2, 0.3]) -> Dict:
    """
    完整的路由质量评估。

    在验证/测试集上计算 Recall@K, NDCG@K, Precision@K，
    并按问题类型分组输出。

    返回：包含所有指标的字典
    """
    from data.dataset import RouterDataset, router_collate_fn
    from torch.utils.data import DataLoader

    dataset = RouterDataset(oracle_file, feat_root, split=split)
    loader  = DataLoader(dataset, batch_size=1, shuffle=False,
                         collate_fn=router_collate_fn)

    encoder.eval()
    router.eval()

    # 按问题类型分组收集结果
    metrics_by_type = defaultdict(lambda: defaultdict(list))
    all_metrics = defaultdict(list)

    print(f"\n评估路由质量（{split}集，{len(dataset)} 个样本）...")

    for batch in tqdm(loader, ncols=80):
        dc_imgs   = batch["dc_imgs"].to(device)
        mv_stats  = batch["mv_stats"].to(device)
        mv_fields = batch["mv_fields"].to(device)
        q_tokens  = batch["query_tokens"].to(device).unsqueeze(0)
        pos_mask  = batch["pos_mask"].numpy().astype(bool)
        soft_lbls = batch["soft_labels"].numpy()
        query_str = batch["query"]

        N = dc_imgs.size(0)

        # 提取GOP向量
        gop_vecs_list = []
        for i in range(N):
            v = encoder(
                dc_imgs[i:i+1],
                mv_stats[i:i+1],
                mv_fields[i:i+1],
            )
            gop_vecs_list.append(v)
        gop_vecs = torch.cat(gop_vecs_list, dim=0)  # (N, 256)

        # 计算分数
        scores = router(gop_vecs, q_tokens).cpu().numpy()  # (N,)

        # 问题类型
        q_type = classify_question(query_str)

        # 计算各指标
        for k_ratio in k_ratios:
            k_label = f"{int(k_ratio*100)}%"

            r = compute_recall_at_k(scores, pos_mask, k_ratio)
            p = compute_precision_at_k(scores, pos_mask, k_ratio)
            n = compute_ndcg_at_k(scores, soft_lbls, k_ratio)

            all_metrics[f"recall@{k_label}"].append(r)
            all_metrics[f"precision@{k_label}"].append(p)
            all_metrics[f"ndcg@{k_label}"].append(n)

            metrics_by_type[q_type][f"recall@{k_label}"].append(r)

    # 计算平均值
    results = {k: float(np.mean(v)) for k, v in all_metrics.items()}

    # 按问题类型分组的结果
    results["by_type"] = {}
    for q_type in ["action", "object", "count", "global", "other"]:
        if q_type in metrics_by_type:
            results["by_type"][q_type] = {
                k: float(np.mean(v))
                for k, v in metrics_by_type[q_type].items()
            }

    return results


def print_routing_results(results: Dict, k_ratios=[0.1, 0.2, 0.3]):
    """美化打印评估结果"""
    print("\n" + "=" * 65)
    print("路由质量评估结果")
    print("=" * 65)

    # 主要指标表格
    header = f"{'指标':<20}" + "".join(
        f"@{int(k*100)}%{'':<6}" for k in k_ratios
    )
    print(header)
    print("-" * 65)

    for metric_prefix in ["recall", "precision", "ndcg"]:
        row = f"{metric_prefix:<20}"
        for k in k_ratios:
            key = f"{metric_prefix}@{int(k*100)}%"
            val = results.get(key, 0.0)
            row += f"{val:.4f}{'':>6}"
        print(row)

    # 按问题类型分组
    if "by_type" in results:
        print("\n按问题类型分组的 Recall@20%:")
        print("-" * 65)
        for q_type, type_metrics in results["by_type"].items():
            val = type_metrics.get("recall@20%", 0.0)
            bar = "█" * int(val * 20)
            print(f"  {q_type:<12}: {val:.4f}  {bar}")

    print("=" * 65)


# ════════════════════════════════════════════════════════════════════════════
# 端到端准确率评估
# ════════════════════════════════════════════════════════════════════════════

def evaluate_e2e_accuracy(pipeline:     CDQALEPipeline,
                           test_data:   List[Dict],
                           vlm_fn,
                           top_k:       int = 10,
                           k_ratios:    List[float] = [0.1, 0.2, 0.3]) -> Dict:
    """
    端到端准确率评估：
    用 CD-QALE 选出的帧喂给 VLM，与全量帧的 VLM 答案对比。

    参数：
        pipeline:   CDQALEPipeline 实例
        test_data:  [{"video_path", "query", "answer"}, ...]
        vlm_fn:     function(frames, query) → str，调用VLM的接口
        top_k:      选取的GOP数量

    返回：
        {
            "full_accuracy":  0.85,   # 全量帧的准确率（上限）
            "cdqale_accuracy": 0.83,  # CD-QALE的准确率
            "accuracy_drop":   0.02,  # 准确率差距（越小越好）
            "avg_decode_ratio": 0.15, # 平均只解码15%的帧
        }
    """
    print(f"\n端到端准确率评估（{len(test_data)} 个样本）...")

    full_correct   = 0
    cdqale_correct = 0
    decode_ratios  = []

    for item in tqdm(test_data, ncols=80):
        video_path   = item["video_path"]
        query        = item["query"]
        ground_truth = item["answer"]

        # 全量帧推理（baseline）
        try:
            import cv2
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            # 均匀采样至多32帧
            sample_indices = np.linspace(0, total_frames - 1, 32, dtype=int)
            full_frames = []
            for idx in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    full_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            cap.release()

            full_answer = vlm_fn(full_frames, query)
            if _is_correct(full_answer, ground_truth):
                full_correct += 1
        except Exception as e:
            continue

        # CD-QALE推理
        try:
            result = pipeline.route(video_path, query, top_k=top_k)
            decode_ratios.append(result.decode_ratio)

            from inference.pipeline import extract_selected_frames
            selected_frames = extract_selected_frames(
                video_path, result.selected_gops, fps_sample=2.0
            )

            cdqale_answer = vlm_fn(selected_frames, query)
            if _is_correct(cdqale_answer, ground_truth):
                cdqale_correct += 1
        except Exception as e:
            continue

    n = len(test_data)
    return {
        "full_accuracy":     full_correct / n,
        "cdqale_accuracy":   cdqale_correct / n,
        "accuracy_drop":     (full_correct - cdqale_correct) / n,
        "avg_decode_ratio":  np.mean(decode_ratios) if decode_ratios else 0.0,
        "compute_saved":     1.0 - np.mean(decode_ratios) if decode_ratios else 0.0,
    }


def _is_correct(predicted: str, ground_truth: str,
                threshold: float = 0.5) -> bool:
    """
    判断答案是否正确。

    简单版本：检查关键词是否出现。
    完整版本应使用专业的评测指标（如 VQA accuracy, CIDEr 等）。
    """
    pred_lower = predicted.lower().strip()
    gt_lower   = ground_truth.lower().strip()

    # 完全匹配
    if pred_lower == gt_lower:
        return True

    # 包含关键词
    # 分词后检查 ground_truth 的主要词是否在预测中出现
    gt_words = set(gt_lower.split())
    pred_words = set(pred_lower.split())
    overlap = len(gt_words & pred_words)
    return overlap / max(len(gt_words), 1) >= threshold


# ════════════════════════════════════════════════════════════════════════════
# 效率评估
# ════════════════════════════════════════════════════════════════════════════

def benchmark_efficiency(pipeline:   CDQALEPipeline,
                          video_path: str,
                          n_queries:  int = 50) -> Dict:
    """
    延迟基准测试：测量各阶段的平均耗时。

    参数：
        video_path: 测试视频路径
        n_queries:  测试的查询数量（越多越准确）

    返回：各阶段的平均延迟（毫秒）
    """
    test_queries = [
        f"这是第{i}个测试查询" for i in range(n_queries)
    ]

    timings = {
        "parse_ms":  [],
        "encode_ms": [],
        "route_ms":  [],
        "total_ms":  [],
    }

    print(f"\n延迟基准测试（{n_queries} 个查询）...")

    for query in tqdm(test_queries, ncols=80):
        result = pipeline.route(video_path, query, top_k=10)
        timings["parse_ms"].append(result.t_parse_ms)
        timings["encode_ms"].append(result.t_encode_ms)
        timings["route_ms"].append(result.t_route_ms)
        timings["total_ms"].append(result.t_total_ms)

    # 注意：第一次调用包含解析和编码时间，后续调用使用缓存
    first_call  = timings["total_ms"][0]
    cached_avg  = float(np.mean(timings["total_ms"][1:]))

    return {
        "first_call_ms":   first_call,   # 首次调用（含解析+编码）
        "cached_avg_ms":   cached_avg,   # 缓存命中的平均延迟（只需路由）
        "parse_avg_ms":    float(np.mean(timings["parse_ms"][:1])),
        "encode_avg_ms":   float(np.mean(timings["encode_ms"][:1])),
        "route_avg_ms":    float(np.mean(timings["route_ms"])),
        "route_p95_ms":    float(np.percentile(timings["route_ms"], 95)),
    }


def print_efficiency_results(results: Dict):
    """打印效率测试结果"""
    print("\n" + "=" * 50)
    print("推理延迟分析")
    print("=" * 50)
    print(f"  首次调用（含解析+编码）: {results['first_call_ms']:>8.1f} ms")
    print(f"    └─ 码流解析 (Pass 1): {results['parse_avg_ms']:>8.1f} ms")
    print(f"    └─ GOP编码 (网络A):   {results['encode_avg_ms']:>8.1f} ms")
    print(f"  后续调用（缓存命中）:   {results['cached_avg_ms']:>8.1f} ms")
    print(f"    └─ 路由打分 (网络B):  {results['route_avg_ms']:>8.1f} ms")
    print(f"    └─ 路由打分 P95:      {results['route_p95_ms']:>8.1f} ms")
    print("=" * 50)
    print(f"  多轮对话场景（同一视频多次提问）:")
    print(f"  每次额外延迟仅约 {results['route_avg_ms']:.1f}ms，对用户完全不可感知")


# ════════════════════════════════════════════════════════════════════════════
# 主评估流程
# ════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="CD-QALE 评估脚本")
    parser.add_argument("--mode",       default="routing",
                        choices=["routing", "e2e", "efficiency", "all"],
                        help="评估模式")
    parser.add_argument("--checkpoint", default="checkpoints/router_best.pt",
                        help="模型检查点路径")
    parser.add_argument("--oracle",     default="data/oracle_labels.json",
                        help="Oracle标签文件")
    parser.add_argument("--data_root",  default="data",
                        help="数据根目录")
    parser.add_argument("--device",     default="cuda",
                        help="评估设备")
    parser.add_argument("--output",     default="results/eval_results.json",
                        help="结果保存路径")
    parser.add_argument("--test_video", default="",
                        help="效率测试用的视频文件")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    all_results = {}

    # ── 路由质量评估 ──────────────────────────────────────────────────────────
    if args.mode in ("routing", "all"):
        if not os.path.exists(args.oracle):
            print(f"跳过路由评估：找不到Oracle标签文件 {args.oracle}")
        else:
            # 加载模型
            encoder = CDEncoder(ENC_CFG)
            router  = CDQALERouter(RTR_CFG)

            if os.path.exists(args.checkpoint):
                ckpt = torch.load(args.checkpoint, map_location=device)
                encoder.load_state_dict(ckpt["encoder_state"])
                router.load_state_dict(ckpt["router_state"])

            encoder.to(device)
            router.to(device)

            routing_results = evaluate_routing(
                encoder, router,
                oracle_file=args.oracle,
                feat_root=args.data_root,
                device=str(device),
                split="val",
            )
            print_routing_results(routing_results)
            all_results["routing"] = routing_results

    # ── 效率基准测试 ──────────────────────────────────────────────────────────
    if args.mode in ("efficiency", "all"):
        if not args.test_video or not os.path.exists(args.test_video):
            print("跳过效率测试：请用 --test_video 指定测试视频")
        else:
            pipeline = CDQALEPipeline(args.checkpoint, device=args.device)
            efficiency_results = benchmark_efficiency(pipeline, args.test_video)
            print_efficiency_results(efficiency_results)
            all_results["efficiency"] = efficiency_results

    # ── 保存结果 ──────────────────────────────────────────────────────────────
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n完整评估结果已保存到: {args.output}")


if __name__ == "__main__":
    main()
