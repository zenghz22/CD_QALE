#!/usr/bin/env python3
"""Evaluate CD-QALE routing on the validation split of QVHighlights oracle labels.

This is a feature-cache based Step6: it loads HDF5 GOP features and a router
checkpoint, scores validation queries, reports recall/hit-any/decode-ratio, and
prints positive-GOP statistics.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from statistics import mean, median
from typing import Dict, List

import numpy as np
import torch


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


sys.path.insert(0, str(repo_root()))

from data.dataset import load_gop_features  # noqa: E402
from models.network_a import CDEncoder  # noqa: E402
from models.network_b import CDQALERouter  # noqa: E402


def load_labels(oracle_file: Path, split: str, split_ratio: float) -> List[dict]:
    data = json.loads(oracle_file.read_text(encoding="utf-8"))
    n_train = int(len(data) * split_ratio)
    if split == "train":
        return data[:n_train]
    if split == "val":
        return data[n_train:]
    return data


def pos_stats(labels: List[dict]) -> Dict[str, float]:
    counts = [len(x.get("positive_gops", [])) for x in labels]
    n_gops = [int(x.get("n_gops", 0)) for x in labels]
    ratios = [c / max(n, 1) for c, n in zip(counts, n_gops)]
    return {
        "count": len(labels),
        "avg_pos_gops": float(mean(counts)) if counts else 0.0,
        "median_pos_gops": float(median(counts)) if counts else 0.0,
        "min_pos_gops": float(min(counts)) if counts else 0.0,
        "max_pos_gops": float(max(counts)) if counts else 0.0,
        "avg_n_gops": float(mean(n_gops)) if n_gops else 0.0,
        "avg_pos_ratio": float(mean(ratios)) if ratios else 0.0,
    }


@torch.no_grad()
def encode_features(encoder: CDEncoder, feats: dict, device: torch.device, batch_size: int) -> torch.Tensor:
    n_gops = feats["dc_thumbnails"].shape[0]
    dc_windows, mv_stat_windows, mv_field_windows = [], [], []
    for i in range(n_gops):
        window = [max(0, i - 1), i, min(n_gops - 1, i + 1)]
        dc_windows.append(feats["dc_thumbnails"][window])
        mv_stat_windows.append(feats["mv_stats"][window])
        mv_field_windows.append(feats["mv_fields"][window])

    dc = torch.tensor(np.stack(dc_windows), dtype=torch.float32)
    ms = torch.tensor(np.stack(mv_stat_windows), dtype=torch.float32)
    mf = torch.tensor(np.stack(mv_field_windows), dtype=torch.float32)

    outs = []
    for start in range(0, n_gops, batch_size):
        end = min(start + batch_size, n_gops)
        outs.append(
            encoder(
                dc[start:end].to(device),
                ms[start:end].to(device),
                mf[start:end].to(device),
                return_projections=False,
            ).cpu()
        )
    return torch.cat(outs, dim=0)


def parse_ratios(raw: str) -> List[float]:
    return [float(x) for x in raw.split(",") if x.strip()]


def recall_distribution(values: List[float]) -> Dict[str, object]:
    """Compact distribution stats for per-query oracle recall values."""
    if not values:
        return {
            "median": 0.0,
            "p25": 0.0,
            "p75": 0.0,
            "zero_recall_rate": 0.0,
            "full_recall_rate": 0.0,
            "histogram_bins": ["0", "(0,0.2]", "(0.2,0.4]", "(0.4,0.6]", "(0.6,0.8]", "(0.8,1.0]"],
            "histogram_counts": [0, 0, 0, 0, 0, 0],
        }

    arr = np.asarray(values, dtype=np.float32)
    counts = [
        int(np.sum(arr == 0.0)),
        int(np.sum((arr > 0.0) & (arr <= 0.2))),
        int(np.sum((arr > 0.2) & (arr <= 0.4))),
        int(np.sum((arr > 0.4) & (arr <= 0.6))),
        int(np.sum((arr > 0.6) & (arr <= 0.8))),
        int(np.sum((arr > 0.8) & (arr <= 1.0))),
    ]
    return {
        "median": float(np.median(arr)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "zero_recall_rate": float(np.mean(arr == 0.0)),
        "full_recall_rate": float(np.mean(arr >= 1.0)),
        "histogram_bins": ["0", "(0,0.2]", "(0.2,0.4]", "(0.4,0.6]", "(0.6,0.8]", "(0.8,1.0]"],
        "histogram_counts": counts,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run val-only Step6 routing evaluation on QVHighlights oracle labels")
    p.add_argument("--oracle-file", type=Path, required=True)
    p.add_argument("--feature-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", choices=["train", "val", "all"], default="val")
    p.add_argument("--split-ratio", type=float, default=0.9)
    p.add_argument("--topk-ratios", default="0.1,0.2,0.3")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--encode-batch-size", type=int, default=128)
    p.add_argument("--output", type=Path, default=None, help="Optional JSON summary path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    labels = load_labels(args.oracle_file.expanduser().resolve(), args.split, args.split_ratio)
    ratios = parse_ratios(args.topk_ratios)
    if not labels:
        raise RuntimeError(f"No labels for split={args.split}")

    ckpt = torch.load(args.checkpoint.expanduser().resolve(), map_location=device, weights_only=True)
    encoder = CDEncoder().to(device).eval()
    router = CDQALERouter().to(device).eval()
    encoder.load_state_dict(ckpt["encoder_state"])
    router.load_state_dict(ckpt["router_state"], strict=False)

    vector_cache: dict[str, torch.Tensor] = {}
    results = {r: {"recalls": [], "hit_any": [], "decode_ratios": []} for r in ratios}
    timings = []

    for item in labels:
        vid = str(item["video_id"])
        feature_path = args.feature_dir.expanduser().resolve() / f"{vid}.h5"
        if vid not in vector_cache:
            feats = load_gop_features(str(feature_path))
            t0 = time.perf_counter()
            vector_cache[vid] = encode_features(encoder, feats, device, args.encode_batch_size)
            timings.append((time.perf_counter() - t0) * 1000.0)

        gop_vecs = vector_cache[vid].to(device)
        q_tokens = torch.tensor(item["query_tokens"], dtype=torch.long, device=device).unsqueeze(0)
        scores = router(gop_vecs, q_tokens)
        n_gops = int(scores.numel())
        pos = set(int(x) for x in item.get("positive_gops", []) if 0 <= int(x) < n_gops)
        if not pos:
            continue

        for ratio in ratios:
            k = max(1, int(n_gops * ratio))
            topk = set(int(x) for x in scores.topk(k).indices.cpu().tolist())
            hits = len(topk & pos)
            results[ratio]["recalls"].append(hits / len(pos))
            results[ratio]["hit_any"].append(1.0 if hits > 0 else 0.0)
            results[ratio]["decode_ratios"].append(k / max(n_gops, 1))

    summary = {
        "split": args.split,
        "count": len(labels),
        "unique_videos": len({x["video_id"] for x in labels}),
        "pos_gops": pos_stats(labels),
        "avg_encode_ms_per_unique_video": float(mean(timings)) if timings else 0.0,
        "checkpoint": str(args.checkpoint),
        "metrics": {},
    }
    for ratio, vals in results.items():
        summary["metrics"][f"topk@{ratio:g}"] = {
            "avg_oracle_recall": float(mean(vals["recalls"])) if vals["recalls"] else 0.0,
            "hit_any_rate": float(mean(vals["hit_any"])) if vals["hit_any"] else 0.0,
            "avg_decode_ratio": float(mean(vals["decode_ratios"])) if vals["decode_ratios"] else 0.0,
            "recall_distribution": recall_distribution(vals["recalls"]),
        }

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.output:
        args.output.expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        args.output.expanduser().resolve().write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved summary to: {args.output}")


if __name__ == "__main__":
    main()
