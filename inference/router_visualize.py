#!/usr/bin/env python3
"""Visualize uniform, CD-QALE, and AKS/CLIP semantic frame sampling.

Edit the constants below, then run:

    python inference/router_visualize.py

The script performs Network A+B routing and AKS-style CLIP image-text scoring
for one video/query.  It writes a PNG containing up to 20 thumbnails for each
method and a JSON sidecar with exact indices, timestamps, GOPs, and scores.
"""

from __future__ import annotations

import json
import os
import sys
import textwrap
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence

import numpy as np
from PIL import Image
import torch.nn.functional as F

# =============================================================================
# User configuration
# =============================================================================

VIDEO_PATH = "/home/zenghanzhang/cd_qale/dataset_MLVU/mlvu_zhz_sample5/haimian_7.mp4"
PROMPT = "Squidward"
CHECKPOINT = "/home/zenghanzhang/cd_qale/verify_qvhl_trainfull/checkpoints/router_best_infer.pt"

FRAME_BUDGET = 20
TOPK_RATIO = 0.2
THRESHOLD = 0.0
ROUTER_DEVICE = "cpu"

# AKS's CLIP branch scores one frame per second with image/text cosine
# similarity, then uses adaptive recursive temporal splitting before selecting
# frames.  This intentionally mirrors the supplied AKS feature/selection code.
AKS_CLIP_MODEL = "openai/clip-vit-base-patch32"
AKS_DEVICE = "cpu"
AKS_BATCH_SIZE = 32
AKS_CANDIDATE_FPS = 1.0
AKS_T1 = 0.8
AKS_T2 = -100.0
AKS_MAX_DEPTH = 5

OUTPUT_PNG = "router_sampling_visualization.png"
OUTPUT_JSON = "router_sampling_visualization.json"
FIGURE_DPI = 160

# Optional CUDA isolation.  Set a GPU UUID for unambiguous selection, or leave
# empty to preserve CUDA_VISIBLE_DEVICES from the shell.
CUDA_DEVICE_ORDER_OVERRIDE = "PCI_BUS_ID"
CUDA_VISIBLE_DEVICES_OVERRIDE = ""


if CUDA_DEVICE_ORDER_OVERRIDE:
    os.environ["CUDA_DEVICE_ORDER"] = CUDA_DEVICE_ORDER_OVERRIDE
if CUDA_VISIBLE_DEVICES_OVERRIDE:
    os.environ["CUDA_VISIBLE_DEVICES"] = CUDA_VISIBLE_DEVICES_OVERRIDE

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference.pipeline import CDQALEPipeline, GOPResult


@dataclass(frozen=True)
class FrameSpec:
    """A frame selected for visualization, with original-video metadata."""

    frame_idx: int
    timestamp_sec: float
    source: str
    gop_idx: Optional[int] = None
    router_score: Optional[float] = None
    router_rank: Optional[int] = None
    aks_score: Optional[float] = None
    aks_rank: Optional[int] = None
    aks_depth: Optional[int] = None


def uniform_indices(start: int, end: int, count: int) -> List[int]:
    if count <= 0 or end <= start:
        return []
    actual_count = min(count, end - start)
    return np.linspace(start, end - 1, actual_count, dtype=int).tolist()


def probe_video(video_path: str) -> tuple[float, int]:
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if fps <= 0 or frame_count <= 0:
        raise RuntimeError(
            f"Invalid video metadata: fps={fps}, frame_count={frame_count}"
        )
    return fps, frame_count


def select_uniform_frame_specs(
    frame_count: int,
    fps: float,
    frame_budget: int,
) -> List[FrameSpec]:
    return [
        FrameSpec(
            frame_idx=int(frame_idx),
            timestamp_sec=float(frame_idx / fps),
            source="uniform_sparse",
        )
        for frame_idx in uniform_indices(0, frame_count, frame_budget)
    ]


def select_routed_frame_specs(
    selected_gops: Sequence[GOPResult],
    frame_count: int,
    fps: float,
    frame_budget: int,
) -> List[FrameSpec]:
    """Spend the budget in Router rank order, then restore chronology.

    ``selected_gops`` is score ordered.  Stable de-duplication and truncation
    preserve that relevance priority; sorting only the final selection by frame
    index ensures LLaVA/visualization sees the original temporal order.
    """
    if frame_budget <= 0 or frame_count <= 0 or not selected_gops:
        return []

    per_gop = max(1, int(np.ceil(frame_budget / len(selected_gops))))
    candidates: List[FrameSpec] = []
    for rank, gop in enumerate(selected_gops, start=1):
        start_idx = min(
            max(int(float(gop.start_sec) * fps), 0),
            frame_count - 1,
        )
        end_idx = min(
            max(int(float(gop.end_sec) * fps), start_idx + 1),
            frame_count,
        )
        for frame_idx in uniform_indices(start_idx, end_idx, per_gop):
            candidates.append(
                FrameSpec(
                    frame_idx=int(frame_idx),
                    timestamp_sec=float(frame_idx / fps),
                    source="cdqale_routed",
                    gop_idx=int(gop.gop_idx),
                    router_score=float(gop.score),
                    router_rank=rank,
                )
            )

    unique_by_frame: dict[int, FrameSpec] = {}
    for candidate in candidates:
        # Candidates arrive in score order, so the first owner of an overlapping
        # frame is always the higher-ranked GOP.
        unique_by_frame.setdefault(candidate.frame_idx, candidate)

    selected = list(unique_by_frame.values())[:frame_budget]
    return sorted(selected, key=lambda item: item.frame_idx)


def build_aks_candidate_indices(
    frame_count: int,
    video_fps: float,
    candidate_fps: float,
) -> List[int]:
    """Match AKS's regular candidate extraction (one frame/second by default)."""
    if frame_count <= 0 or video_fps <= 0 or candidate_fps <= 0:
        return []
    candidate_count = max(1, int((frame_count / video_fps) * candidate_fps))
    indices = [
        min(int(index * video_fps / candidate_fps), frame_count - 1)
        for index in range(candidate_count)
    ]
    return list(dict.fromkeys(indices))


def score_frames_with_aks_clip(
    video_path: str,
    frame_indices: Sequence[int],
    prompt: str,
    model_name: str,
    device: str,
    batch_size: int,
) -> tuple[List[int], List[float], dict[str, float]]:
    """Run the CLIP scoring branch from AKS on candidate RGB frames."""
    import cv2
    import torch
    from transformers import CLIPModel, CLIPProcessor

    if batch_size <= 0:
        raise ValueError("AKS_BATCH_SIZE must be positive")

    load_start = time.perf_counter()
    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name).to(device)
    model.eval()
    model_load_ms = (time.perf_counter() - load_start) * 1000.0

    with torch.inference_mode():
        text_inputs = processor(
            text=[prompt],
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(device)
        text_outputs = model.get_text_features(**text_inputs)
        text_features = text_outputs.pooler_output          # 提取实际张量
        text_features = F.normalize(text_features, dim=-1)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open video: {video_path}")

    scoring_start = time.perf_counter()
    successful_indices: List[int] = []
    scores: List[float] = []
    for offset in range(0, len(frame_indices), batch_size):
        batch_indices = frame_indices[offset:offset + batch_size]
        images: List[Image.Image] = []
        decoded_indices: List[int] = []
        for frame_idx in batch_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, frame_bgr = cap.read()
            if not ok:
                continue
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            images.append(Image.fromarray(frame_rgb))
            decoded_indices.append(int(frame_idx))
        if not images:
            continue

        image_inputs = processor(
            images=images,
            return_tensors="pt",
            padding=True,
        ).to(device)
        with torch.inference_mode():
            pixel_values = image_inputs["pixel_values"].to(device)
            image_outputs = model.get_image_features(pixel_values=pixel_values)
            image_features = image_outputs.pooler_output          # 提取实际特征张量
            image_features = F.normalize(image_features, dim=-1)
            batch_scores = (image_features @ text_features.T).squeeze(-1)

        successful_indices.extend(decoded_indices)
        scores.extend(float(value) for value in batch_scores.detach().cpu().tolist())

    cap.release()
    scoring_ms = (time.perf_counter() - scoring_start) * 1000.0
    del model
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return successful_indices, scores, {
        "model_load_ms": model_load_ms,
        "frame_scoring_ms": scoring_ms,
    }


def select_aks_frame_specs(
    frame_indices: Sequence[int],
    scores: Sequence[float],
    video_fps: float,
    frame_budget: int,
    t1: float,
    t2: float,
    max_depth: int,
) -> List[FrameSpec]:
    """Apply AKS adaptive recursive temporal splitting to frame scores."""
    if len(frame_indices) != len(scores):
        raise ValueError("AKS frame_indices and scores must have equal length")
    if frame_budget <= 0 or not frame_indices:
        return []
    if max_depth < 0:
        raise ValueError("AKS_MAX_DEPTH must be non-negative")
    # AKS's original 64-frame budget supports depth 5 (64 / 2^5 = 2).
    # Cap depth for smaller budgets so a leaf never receives a zero-frame quota.
    effective_max_depth = min(
        max_depth,
        int(np.floor(np.log2(max(frame_budget, 1)))),
    )

    score_array = np.asarray(scores, dtype=np.float64)
    minimum = float(np.min(score_array))
    maximum = float(np.max(score_array))
    denominator = maximum - minimum
    if denominator <= 1e-12:
        normalized = np.zeros_like(score_array)
    else:
        normalized = (score_array - minimum) / denominator

    selected_positions: List[tuple[int, int]] = []

    def recurse(positions: np.ndarray, depth: int) -> None:
        if positions.size == 0:
            return
        local_scores = normalized[positions]
        top_count = min(frame_budget, positions.size)
        top_positions = np.argsort(-local_scores, kind="stable")[:top_count]
        mean_difference = float(np.mean(local_scores[top_positions]) - np.mean(local_scores))
        standard_deviation = float(np.std(local_scores))

        should_stop = mean_difference > t1 and standard_deviation > t2
        if not should_stop and depth < effective_max_depth and positions.size > 1:
            midpoint = positions.size // 2
            recurse(positions[:midpoint], depth + 1)
            recurse(positions[midpoint:], depth + 1)
            return

        local_budget = int(frame_budget / (2 ** depth))
        chosen_local = np.argsort(-local_scores, kind="stable")[:local_budget]
        selected_positions.extend((int(positions[index]), depth) for index in chosen_local)

    if len(frame_indices) <= frame_budget:
        selected_positions = [(index, 0) for index in range(len(frame_indices))]
    else:
        recurse(np.arange(len(frame_indices), dtype=np.int64), 0)

    # Original AKS sorts selected physical frame numbers before VLM input.
    unique_positions: dict[int, int] = {}
    for position, depth in selected_positions:
        unique_positions.setdefault(position, depth)
    ranked_positions = np.argsort(-score_array, kind="stable")
    target_count = min(frame_budget, len(frame_indices))
    if len(unique_positions) < target_count:
        # AKS's original 64-frame setup divides evenly through depth 5.  Smaller
        # arbitrary budgets (for example 20) can lose slots through integer
        # division, so fill only the remainder with the best unused scores.
        for position in ranked_positions.tolist():
            unique_positions.setdefault(int(position), -1)
            if len(unique_positions) >= target_count:
                break
    elif len(unique_positions) > target_count:
        candidate_set = set(unique_positions)
        keep = set(
            [
                int(position)
                for position in ranked_positions.tolist()
                if int(position) in candidate_set
            ][:target_count]
        )
        unique_positions = {
            position: depth
            for position, depth in unique_positions.items()
            if position in keep
        }
    score_ranks = {
        int(position): rank
        for rank, position in enumerate(ranked_positions.tolist(), start=1)
    }
    specs = [
        FrameSpec(
            frame_idx=int(frame_indices[position]),
            timestamp_sec=float(frame_indices[position] / video_fps),
            source="aks_clip",
            aks_score=float(score_array[position]),
            aks_rank=score_ranks[position],
            aks_depth=depth,
        )
        for position, depth in unique_positions.items()
    ]
    return sorted(specs, key=lambda item: item.frame_idx)


def decode_frame_specs(
    video_path: str,
    specs: Sequence[FrameSpec],
) -> tuple[List[Image.Image], List[FrameSpec]]:
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open video: {video_path}")

    images: List[Image.Image] = []
    successful_specs: List[FrameSpec] = []
    for spec in specs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, spec.frame_idx)
        ok, frame_bgr = cap.read()
        if not ok:
            continue
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        images.append(Image.fromarray(frame_rgb))
        successful_specs.append(spec)
    cap.release()
    return images, successful_specs


def format_thumbnail_label(spec: FrameSpec) -> str:
    base = f"t={spec.timestamp_sec:.2f}s  frame={spec.frame_idx}"
    if spec.source == "cdqale_routed":
        return (
            f"{base}\nGOP={spec.gop_idx}  score={spec.router_score:.3f} "
            f"rank={spec.router_rank}"
        )
    if spec.source == "aks_clip":
        depth_label = "fill" if spec.aks_depth == -1 else str(spec.aks_depth)
        return (
            f"{base}\nCLIP={spec.aks_score:.3f}  rank={spec.aks_rank} "
            f"depth={depth_label}"
        )
    return base


def draw_method_rows(
    axes: np.ndarray,
    start_row: int,
    images: Sequence[Image.Image],
    specs: Sequence[FrameSpec],
) -> None:
    columns = axes.shape[1]
    method_axes = axes[start_row:start_row + 2].reshape(-1)
    for index, axis in enumerate(method_axes):
        axis.set_xticks([])
        axis.set_yticks([])
        if index >= len(images):
            axis.set_facecolor("#eeeeee")
            axis.text(0.5, 0.5, "unused", ha="center", va="center", color="#888888")
            continue
        axis.imshow(images[index])
        axis.set_xlabel(format_thumbnail_label(specs[index]), fontsize=7)
        for spine in axis.spines.values():
            spine.set_linewidth(1.0)
            spine.set_color("#777777")

    # Keep the row width expectation explicit for maintainers changing layout.
    assert len(method_axes) == columns * 2


def plot_sampling_comparison(
    uniform_images: Sequence[Image.Image],
    uniform_specs: Sequence[FrameSpec],
    routed_images: Sequence[Image.Image],
    routed_specs: Sequence[FrameSpec],
    aks_images: Sequence[Image.Image],
    aks_specs: Sequence[FrameSpec],
    route_result: Any,
    fps: float,
    frame_count: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = 10
    figure, axes = plt.subplots(
        6,
        columns,
        figsize=(28, 17),
        constrained_layout=False,
    )

    duration = frame_count / fps
    metadata = (
        f"Video: {VIDEO_PATH}\n"
        f"Prompt: {PROMPT}\n"
        f"Duration={duration:.2f}s, FPS={fps:.3f}, frame budget={FRAME_BUDGET}; "
        f"Top-K ratio={TOPK_RATIO:.1%}, threshold={THRESHOLD:.3f}; "
        f"selected GOPs={len(route_result.selected_gops)}/{route_result.n_total_gops} "
        f"({route_result.decode_ratio:.1%}); AKS={AKS_CLIP_MODEL}, "
        f"candidate FPS={AKS_CANDIDATE_FPS:g}, t1={AKS_T1:g}, depth={AKS_MAX_DEPTH}"
    )
    figure.suptitle("\n".join(textwrap.wrap(metadata, width=150)), fontsize=12, y=0.985)
    figure.text(
        0.01,
        0.77,
        f"Uniform sparse sampling ({len(uniform_specs)} frames, chronological)",
        rotation=90,
        va="center",
        fontsize=11,
        weight="bold",
    )
    figure.text(
        0.01,
        0.49,
        f"CD-QALE routed sampling ({len(routed_specs)} frames, chronological)",
        rotation=90,
        va="center",
        fontsize=11,
        weight="bold",
    )
    figure.text(
        0.01,
        0.20,
        f"AKS CLIP sampling ({len(aks_specs)} frames, chronological)",
        rotation=90,
        va="center",
        fontsize=11,
        weight="bold",
    )

    draw_method_rows(axes, 0, uniform_images, uniform_specs)
    draw_method_rows(axes, 2, routed_images, routed_specs)
    draw_method_rows(axes, 4, aks_images, aks_specs)
    figure.subplots_adjust(left=0.045, right=0.995, top=0.89, bottom=0.04, hspace=0.60, wspace=0.08)
    figure.savefig(OUTPUT_PNG, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(figure)


def serializable_specs(specs: Sequence[FrameSpec]) -> List[dict[str, Any]]:
    return [asdict(spec) for spec in specs]


def main() -> None:
    video_path = Path(VIDEO_PATH)
    checkpoint_path = Path(CHECKPOINT)
    if not video_path.is_file():
        raise FileNotFoundError(f"VIDEO_PATH does not exist: {video_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"CHECKPOINT does not exist: {checkpoint_path}")
    if FRAME_BUDGET <= 0:
        raise ValueError("FRAME_BUDGET must be positive")
    if not 0 < TOPK_RATIO <= 1:
        raise ValueError("TOPK_RATIO must be in (0, 1]")
    if AKS_CANDIDATE_FPS <= 0:
        raise ValueError("AKS_CANDIDATE_FPS must be positive")

    fps, frame_count = probe_video(str(video_path))
    pipeline = CDQALEPipeline(
        checkpoint_path=str(checkpoint_path),
        device=ROUTER_DEVICE,
    )

    parse_start = time.perf_counter()
    gop_features = pipeline._parse_video(str(video_path))
    ratio_probe_parse_ms = (time.perf_counter() - parse_start) * 1000.0
    top_k = max(1, int(np.ceil(len(gop_features) * TOPK_RATIO)))
    route_result = pipeline.route(
        str(video_path),
        PROMPT,
        top_k=top_k,
        score_threshold=THRESHOLD,
    )

    uniform_specs = select_uniform_frame_specs(frame_count, fps, FRAME_BUDGET)
    routed_specs = select_routed_frame_specs(
        route_result.selected_gops,
        frame_count,
        fps,
        FRAME_BUDGET,
    )
    aks_candidate_indices = build_aks_candidate_indices(
        frame_count,
        fps,
        AKS_CANDIDATE_FPS,
    )
    aks_candidate_indices, aks_candidate_scores, aks_timing = score_frames_with_aks_clip(
        str(video_path),
        aks_candidate_indices,
        PROMPT,
        AKS_CLIP_MODEL,
        AKS_DEVICE,
        AKS_BATCH_SIZE,
    )
    aks_specs = select_aks_frame_specs(
        aks_candidate_indices,
        aks_candidate_scores,
        fps,
        FRAME_BUDGET,
        AKS_T1,
        AKS_T2,
        AKS_MAX_DEPTH,
    )
    uniform_images, uniform_specs = decode_frame_specs(str(video_path), uniform_specs)
    routed_images, routed_specs = decode_frame_specs(str(video_path), routed_specs)
    aks_images, aks_specs = decode_frame_specs(str(video_path), aks_specs)

    plot_sampling_comparison(
        uniform_images,
        uniform_specs,
        routed_images,
        routed_specs,
        aks_images,
        aks_specs,
        route_result,
        fps,
        frame_count,
    )

    output = {
        "video_path": str(video_path),
        "prompt": PROMPT,
        "fps": fps,
        "frame_count": frame_count,
        "duration_sec": frame_count / fps,
        "frame_budget": FRAME_BUDGET,
        "topk_ratio": TOPK_RATIO,
        "threshold": THRESHOLD,
        "aks": {
            "clip_model": AKS_CLIP_MODEL,
            "device": AKS_DEVICE,
            "candidate_fps": AKS_CANDIDATE_FPS,
            "candidate_count": len(aks_candidate_indices),
            "t1": AKS_T1,
            "t2": AKS_T2,
            "max_depth": AKS_MAX_DEPTH,
            "model_load_ms": aks_timing["model_load_ms"],
            "frame_scoring_ms": aks_timing["frame_scoring_ms"],
            "candidate_scores": [
                {
                    "frame_idx": int(frame_idx),
                    "timestamp_sec": float(frame_idx / fps),
                    "clip_score": float(score),
                }
                for frame_idx, score in zip(
                    aks_candidate_indices,
                    aks_candidate_scores,
                )
            ],
        },
        "router": {
            "selected_gops": len(route_result.selected_gops),
            "total_gops": route_result.n_total_gops,
            "decode_ratio": route_result.decode_ratio,
            "ratio_probe_parse_ms": ratio_probe_parse_ms,
            "encode_ms": route_result.t_encode_ms,
            "route_ms": route_result.t_route_ms,
            "gops": [asdict(gop) for gop in route_result.selected_gops],
        },
        "uniform_sparse_frames": serializable_specs(uniform_specs),
        "cdqale_routed_frames": serializable_specs(routed_specs),
        "aks_clip_frames": serializable_specs(aks_specs),
        "output_png": OUTPUT_PNG,
    }
    Path(OUTPUT_JSON).write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(route_result.summary())
    print(
        f"AKS CLIP: candidates={len(aks_candidate_indices)}, "
        f"selected={len(aks_specs)}, scoring={aks_timing['frame_scoring_ms']:.1f}ms"
    )
    print(f"Visualization: {OUTPUT_PNG}")
    print(f"Metadata JSON: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()