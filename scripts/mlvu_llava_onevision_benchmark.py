#!/usr/bin/env python3
"""
MLVU + LLaVA-OneVision end-to-end benchmark for CD-QALE routing.

Compares:
  1) baseline: uniformly sample frames from the whole video and run LLaVA-OneVision;
  2) routed: use CD-QALE Network A+B to select GOPs, then sample frames only from
     selected GOP windows and run the same LLaVA-OneVision model.

Manifest format: JSONL or JSON list. Each item should contain a video path and prompt.
Accepted video keys: video, video_path, path, video_file
Accepted prompt keys: prompt, question, query
Optional keys: id, answer
"""

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from inference.pipeline import CDQALEPipeline  # noqa: E402


# ═══════════════════════════════════════════════════════════════════════════════
# User-editable config.
#
# You can run this script with only:
#     python scripts/mlvu_llava_onevision_benchmark.py
# after filling MANIFEST and CHECKPOINT below. CLI arguments still override these
# values when provided.
# ═══════════════════════════════════════════════════════════════════════════════
MANIFEST = "/home/zenghanzhang/cd_qale/dataset_MLVU/manifest.jsonl"
VIDEO_ROOT = "/home/zenghanzhang/cd_qale/dataset_MLVU/mlvu_zhz_sample5"
CHECKPOINT = "/home/zenghanzhang/cd_qale/verify_qvhl_trainfull/checkpoints/router_best_infer.pt"
LLAVA_MODEL = "llava-hf/llava-onevision-qwen2-7b-ov-hf"
OUTPUT_JSON = "/home/zenghanzhang/cd_qale/mlvu_llavaov.json"
NUM_SAMPLES = -1          # <=0 means all samples in the manifest
TOPK = 0                 # >0 uses fixed K; <=0 uses TOPK_RATIO
TOPK_RATIO = 0.2
THRESHOLD = 0.8
MAX_FRAMES_FULL = 100
MAX_FRAMES_ROUTED = 20
MAX_NEW_TOKENS = 32
# LLaVA-OneVision has a dedicated video path with temporal pooling.  Treating
# every sampled frame as an independent high-resolution image can expand each
# frame into thousands of visual tokens and exhaust the text context window.
VLM_INPUT_MODE = "video"  # "video" (recommended) or "images" (debug only)
VLM_FRAME_MAX_SIDE = 384   # Resize before the processor; <= 0 keeps source size.

ROUTER_DEVICE = "cuda"
VLM_DEVICE = "cuda"
VLM_DEVICE_MAP = ""  # auto is safer for 7B models; use "" to call model.to(VLM_DEVICE)
DTYPE = "bfloat16"       # one of: auto, float32, float16, bfloat16
SKIP_BASELINE = False
SKIP_ROUTED = False

VIDEO_KEYS = ("video", "video_path", "path", "video_file")
PROMPT_KEYS = ("prompt", "question", "query")


def now_ms() -> float:
    return time.perf_counter() * 1000.0


def report(message: str = "") -> None:
    """Emit an immediately flushed line for redirected benchmark logs."""
    print(message, flush=True)


def format_ms(value: float) -> str:
    return f"{float(value):,.1f} ms"


def process_rss_mb() -> float:
    """Return max resident set size in MB on Linux/macOS."""
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # Linux reports KB. The experiment target is Linux.
    return rss / 1024.0


def read_manifest(path: Path, limit: int) -> List[Dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    else:
        obj = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(obj, dict):
            for key in ("data", "items", "annotations", "examples"):
                if key in obj and isinstance(obj[key], list):
                    obj = obj[key]
                    break
        if not isinstance(obj, list):
            raise ValueError(f"Manifest must be JSONL or a JSON list/dict-with-list: {path}")
        rows = obj
    return rows[:limit] if limit > 0 else rows


def first_present(item: Dict[str, Any], keys: Sequence[str]) -> Optional[Any]:
    for key in keys:
        if key in item and item[key] not in (None, ""):
            return item[key]
    return None


def normalize_item(item: Dict[str, Any], video_root: Path, index: int) -> Dict[str, Any]:
    video_value = first_present(item, VIDEO_KEYS)
    prompt_value = first_present(item, PROMPT_KEYS)
    if video_value is None or prompt_value is None:
        raise ValueError(f"Item #{index} lacks video/prompt fields: keys={sorted(item.keys())}")

    video_path = Path(str(video_value))
    if not video_path.is_absolute():
        video_path = video_root / video_path
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found for item #{index}: {video_path}")

    return {
        "id": str(item.get("id") or item.get("qid") or item.get("uid") or index),
        "video": str(video_path),
        "prompt": str(prompt_value),
        "answer": item.get("answer"),
        "raw": item,
    }


def uniform_indices(start: int, end: int, max_count: int) -> List[int]:
    if max_count <= 0 or end <= start:
        return []
    count = min(max_count, max(1, end - start))
    return np.linspace(start, end - 1, count, dtype=int).tolist()


def select_video_frame_indices(
    frame_count: int,
    fps: float,
    max_frames: int,
    segments: Optional[Sequence[Tuple[float, float]]] = None,
) -> List[int]:
    """Choose unique frames, then restore their original video order.

    Routed segments arrive in relevance-score order.  That order is retained
    while enforcing the frame budget, so higher-ranked segments still win when
    the budget is smaller than the candidate set.  The final indices are then
    sorted chronologically because a video model interprets array order as
    temporal order.
    """
    if frame_count <= 0 or max_frames <= 0:
        return []

    if segments:
        valid_segments = [
            (max(0.0, start_sec), max(0.0, end_sec))
            for start_sec, end_sec in segments
            if end_sec > start_sec
        ]
        per_segment = max(
            1,
            int(np.ceil(max_frames / max(len(valid_segments), 1))),
        )
        candidates: List[int] = []
        for start_sec, end_sec in valid_segments:
            start_idx = int(start_sec * fps) if fps > 0 else 0
            end_idx = int(end_sec * fps) if fps > 0 else frame_count
            start_idx = min(max(start_idx, 0), frame_count - 1)
            end_idx = min(max(end_idx, start_idx + 1), frame_count)
            candidates.extend(uniform_indices(start_idx, end_idx, per_segment))

        # Stable de-duplication prevents overlapping GOP intervals from using
        # multiple budget slots for the same physical frame.
        unique_candidates = list(dict.fromkeys(int(index) for index in candidates))
        selected = unique_candidates[:max_frames]
    else:
        selected = uniform_indices(0, frame_count, max_frames)

    return sorted(selected)



def sample_video_frames(
    video_path: str,
    max_frames: int,
    segments: Optional[Sequence[Tuple[float, float]]] = None,
) -> Tuple[List[Image.Image], Dict[str, Any]]:
    import cv2

    t0 = now_ms()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames: List[Image.Image] = []

    frame_indices = select_video_frame_indices(
        frame_count,
        fps,
        max_frames,
        segments,
    )

    sampled_frame_indices: List[int] = []
    for frame_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame_bgr = cap.read()
        if ok:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame_rgb))
            sampled_frame_indices.append(int(frame_idx))

    cap.release()
    return frames, {
        "decode_ms": now_ms() - t0,
        "fps": fps,
        "frame_count": float(frame_count),
        "sampled_frames": float(len(frames)),
        "sampled_frame_indices": sampled_frame_indices,
        "sampled_timestamps_sec": [
            frame_idx / fps if fps > 0 else None
            for frame_idx in sampled_frame_indices
        ],
        "temporal_order": "chronological",
    }

def normalize_device_map(device_map: str) -> Optional[str]:
    value = str(device_map or "").strip()
    if value.lower() in ("", "none", "false", "no"):
        return None
    return value


def infer_input_device(model: Any, fallback_device: str) -> str:
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict):
        for device in device_map.values():
            device_text = str(device)
            if device_text.startswith("cuda"):
                return device_text
        for device in device_map.values():
            device_text = str(device)
            if device_text not in ("cpu", "disk", "meta"):
                return device_text
    return str(next(model.parameters()).device) if hasattr(model, "parameters") else fallback_device


def load_llava(model_name: str, device: str, dtype_name: str, device_map: str):
    import torch
    from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "auto": "auto",
    }
    dtype = dtype_map[dtype_name]
    device_map_arg = normalize_device_map(device_map)
    processor_t0 = now_ms()
    processor = AutoProcessor.from_pretrained(model_name)
    processor_load_ms = now_ms() - processor_t0
    model_kwargs = {
        "torch_dtype": dtype,
        "low_cpu_mem_usage": True,
    }
    if device_map_arg is not None:
        model_kwargs["device_map"] = device_map_arg
    model_t0 = now_ms()
    model = LlavaOnevisionForConditionalGeneration.from_pretrained(
        model_name,
        **model_kwargs,
    )
    if device_map_arg is None:
        model = model.to(device)
    model.eval()
    model_load_ms = now_ms() - model_t0
    return processor, model, {
        "processor_load_ms": processor_load_ms,
        "model_load_ms": model_load_ms,
        "vlm_load_ms": processor_load_ms + model_load_ms,
        "input_device": infer_input_device(model, device),
        "device_map": device_map_arg or "disabled",
    }


def build_chat_prompt(processor: Any, prompt: str, n_frames: int, input_mode: str) -> str:
    if input_mode == "video":
        content = [{"type": "video"}]
    elif input_mode == "images":
        content = [{"type": "image"} for _ in range(n_frames)]
    else:
        raise ValueError(f"Unsupported VLM input mode: {input_mode!r}; use 'video' or 'images'")
    content.append({"type": "text", "text": prompt})
    conversation = [{"role": "user", "content": content}]
    return processor.apply_chat_template(conversation, add_generation_prompt=True)



def model_context_limit(model: Any) -> int:
    """Return the text-context capacity when exposed by the HF config."""
    config = getattr(model, "config", None)
    for candidate in (config, getattr(config, "text_config", None)):
        value = getattr(candidate, "max_position_embeddings", None)
        if value is not None and int(value) > 0:
            return int(value)
    return 0


def resize_frames_for_vlm(
    frames: Sequence[Image.Image],
    max_side: int,
) -> Tuple[List[Image.Image], Dict[str, int]]:
    """Downscale source frames before VLM preprocessing while preserving aspect ratio."""
    if not frames:
        return [], {"source_max_side": 0, "input_max_side": 0}

    source_max_side = max(max(frame.size) for frame in frames)
    if max_side <= 0:
        return list(frames), {
            "source_max_side": int(source_max_side),
            "input_max_side": int(source_max_side),
        }

    resized: List[Image.Image] = []
    for frame in frames:
        width, height = frame.size
        longest = max(width, height)
        if longest <= max_side:
            resized.append(frame)
            continue
        scale = max_side / longest
        target = (max(1, round(width * scale)), max(1, round(height * scale)))
        resized.append(frame.resize(target, Image.Resampling.BICUBIC))

    return resized, {
        "source_max_side": int(source_max_side),
        "input_max_side": int(max(max(frame.size) for frame in resized)),
    }


def run_llava(
    processor: Any,
    model: Any,
    frames: Sequence[Image.Image],
    prompt: str,
    device: str,
    max_new_tokens: int,
    input_mode: str,
    frame_max_side: int,
) -> Dict[str, Any]:
    import torch

    if len(frames) == 0:
        raise ValueError("No frames sampled for VLM inference")

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    rss_before = process_rss_mb()
    t0 = now_ms()
    frames, resize_info = resize_frames_for_vlm(frames, frame_max_side)
    text = build_chat_prompt(processor, prompt, len(frames), input_mode)
    if input_mode == "video":
        # A (T, H, W, C) uint8 NumPy array is the standard Transformers video
        # processor input format.  It activates LLaVA-OneVision's video path
        # rather than treating T frames as T independent any-resolution images.
        video = np.stack([np.asarray(frame.convert("RGB")) for frame in frames], axis=0)
        inputs = processor(videos=video, text=text, return_tensors="pt").to(device)
    else:
        inputs = processor(images=list(frames), text=text, return_tensors="pt").to(device)
    preprocess_ms = now_ms() - t0
    input_len = int(inputs["input_ids"].shape[-1])
    context_limit = model_context_limit(model)
    if context_limit and input_len > context_limit:
        raise ValueError(
            "VLM 输入 token 数超出上下文窗口："
            f"{input_len} > {context_limit}。请降低 MAX_FRAMES_FULL / "
            "MAX_FRAMES_ROUTED，或降低视频分辨率。"
        )

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    t1 = now_ms()
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    generate_ms = now_ms() - t1

    input_len = int(inputs["input_ids"].shape[-1])
    generated = output_ids[:, input_len:]
    answer = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()

    peak_vram_mb = 0.0
    if device.startswith("cuda") and torch.cuda.is_available():
        peak_vram_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)

    return {
        "answer": answer,
        "preprocess_ms": preprocess_ms,
        # generate() includes both the vision encoder (ViT) and the language
        # model.  Separating them requires model-specific hooks, so keep the
        # combined value explicit rather than reporting a misleading split.
        "generate_vit_llm_ms": generate_ms,
        "vlm_ms": preprocess_ms + generate_ms,
        "rss_delta_mb": max(0.0, process_rss_mb() - rss_before),
        "peak_vram_mb": peak_vram_mb,
        "n_frames": len(frames),
        "input_mode": input_mode,
        **resize_info,
        "input_tokens": input_len,
        "context_limit_tokens": context_limit,
    }


def route_with_ratio(
    pipeline: CDQALEPipeline,
    video_path: str,
    prompt: str,
    topk: int,
    topk_ratio: float,
    threshold: float,
) -> Tuple[Any, Dict[str, Any]]:
    """Route a query and expose ratio-probe/cache timing for fair logging.

    With ratio selection we must first know the number of GOPs.  That probe can
    trigger expensive compressed-domain parsing on a cold cache, while the
    following ``pipeline.route`` sees the cache and reports 0 ms parsing.  Keep
    this probe in the benchmark timing instead of silently losing it.
    """
    feature_cached_before = video_path in pipeline._feature_cache
    vector_cached_before = video_path in pipeline._vector_cache
    t_total = now_ms()
    ratio_probe_parse_ms = 0.0
    if topk > 0:
        route_result = pipeline.route(video_path, prompt, top_k=topk, score_threshold=threshold)
    else:
        probe_t0 = now_ms()
        gops = pipeline._parse_video(video_path)
        ratio_probe_parse_ms = now_ms() - probe_t0
        k = max(1, int(np.ceil(len(gops) * topk_ratio)))
        route_result = pipeline.route(video_path, prompt, top_k=k, score_threshold=threshold)
    return route_result, {
        "feature_cache_hit_before": feature_cached_before,
        "vector_cache_hit_before": vector_cached_before,
        "ratio_probe_parse_ms": ratio_probe_parse_ms,
        "route_wall_ms": now_ms() - t_total,
    }


def selected_segments(route_result: Any) -> List[Tuple[float, float]]:
    return [(float(g.start_sec), float(g.end_sec)) for g in route_result.selected_gops]


def route_to_dict(route_result: Any, benchmark_timing: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "n_total_gops": route_result.n_total_gops,
        "decode_ratio_gop": route_result.decode_ratio,
        "timing_ms": {
            "parse": route_result.t_parse_ms + benchmark_timing["ratio_probe_parse_ms"],
            "ratio_probe_parse": benchmark_timing["ratio_probe_parse_ms"],
            "encode": route_result.t_encode_ms,
            "route": route_result.t_route_ms,
            "pipeline_total": route_result.t_total_ms,
            "wall_total": benchmark_timing["route_wall_ms"],
        },
        "cache": {
            "feature_cache_hit_before": benchmark_timing["feature_cache_hit_before"],
            "vector_cache_hit_before": benchmark_timing["vector_cache_hit_before"],
        },
        "selected_gops": [
            {
                "gop_idx": int(g.gop_idx),
                "start_sec": float(g.start_sec),
                "end_sec": float(g.end_sec),
                "score": float(g.score),
            }
            for g in route_result.selected_gops
        ],
    }


def write_json(path: Path, metadata: Dict[str, Any], records: List[Dict[str, Any]]) -> None:
    """Persist detail records; the terminal log is the human-readable report."""
    payload = {"metadata": metadata, "records": records}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def print_summary(records: List[Dict[str, Any]]) -> None:
    """Print concise aggregate metrics after the per-sample detailed report."""
    report("\n[汇总]")
    for name in ("baseline", "routed"):
        runs = [record[name] for record in records if name in record]
        if not runs:
            continue
        total_ms = np.mean([run["total_ms"] for run in runs])
        decode_ms = np.mean([run["decode"]["decode_ms"] for run in runs])
        processor_ms = np.mean([run["vlm"]["preprocess_ms"] for run in runs])
        generate_ms = np.mean([run["vlm"]["generate_vit_llm_ms"] for run in runs])
        frames = np.mean([run["vlm"]["n_frames"] for run in runs])
        report(
            f"  {name}: total={format_ms(total_ms)}, decode={format_ms(decode_ms)}, "
            f"processor={format_ms(processor_ms)}, ViT+LLM={format_ms(generate_ms)}, "
            f"frames={frames:.1f}"
        )

    comparisons = [record["comparison"] for record in records if "comparison" in record]
    if comparisons:
        baseline_total = sum(record["baseline"]["total_ms"] for record in records if "comparison" in record)
        routed_total = sum(record["routed"]["total_ms"] for record in records if "comparison" in record)
        cold_comparisons = [
            record["comparison"]
            for record in records
            if "comparison" in record
            and not record["routed"]["router"]["cache"]["feature_cache_hit_before"]
        ]
        warm_comparisons = [
            record["comparison"]
            for record in records
            if "comparison" in record
            and record["routed"]["router"]["cache"]["feature_cache_hit_before"]
        ]
        report(
            f"  整体端到端加速比: {baseline_total / routed_total:.2f}x | "
            f"总节省: {format_ms(sum(row['saved_ms'] for row in comparisons))}"
        )
        report(f"  单样本平均加速比: {np.mean([row['speedup'] for row in comparisons]):.2f}x")
        if cold_comparisons:
            report(f"  冷缓存样本: {len(cold_comparisons)} | 平均加速比={np.mean([row['speedup'] for row in cold_comparisons]):.2f}x")
        if warm_comparisons:
            report(f"  热缓存样本: {len(warm_comparisons)} | 平均加速比={np.mean([row['speedup'] for row in warm_comparisons]):.2f}x")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark full-video LLaVA vs CD-QALE-routed LLaVA on a small MLVU subset.")
    parser.add_argument("--manifest", default=MANIFEST, help="JSONL/JSON file containing video + prompt entries")
    parser.add_argument("--video-root", default=VIDEO_ROOT, help="Root used for relative video paths in manifest")
    parser.add_argument("--checkpoint", default=CHECKPOINT, help="CD-QALE router_best_infer.pt or compatible checkpoint")
    parser.add_argument("--llava-model", default=LLAVA_MODEL)
    parser.add_argument("--output-json", default=OUTPUT_JSON)
    parser.add_argument("--num-samples", type=int, default=NUM_SAMPLES, help="Number of manifest items to run; <=0 means all")
    parser.add_argument("--topk", type=int, default=TOPK, help="Fixed GOP top-k; if <=0, use --topk-ratio")
    parser.add_argument("--topk-ratio", type=float, default=TOPK_RATIO)
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--max-frames-full", type=int, default=MAX_FRAMES_FULL)
    parser.add_argument("--max-frames-routed", type=int, default=MAX_FRAMES_ROUTED)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--vlm-input-mode", choices=("video", "images"), default=VLM_INPUT_MODE,
                        help="Use LLaVA video processing (recommended) or independent image inputs")
    parser.add_argument("--vlm-frame-max-side", type=int, default=VLM_FRAME_MAX_SIDE,
                        help="Downscale sampled frames before VLM processing; <=0 keeps source resolution")
    parser.add_argument("--router-device", default=ROUTER_DEVICE, help="cpu or cuda for Network A+B")
    parser.add_argument("--vlm-device", default=VLM_DEVICE, help="cuda or cpu for LLaVA-OneVision")
    parser.add_argument("--vlm-device-map", default=VLM_DEVICE_MAP, help="Transformers device_map; default auto, use empty string to disable")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default=DTYPE)
    parser.add_argument("--skip-baseline", action="store_true", default=SKIP_BASELINE)
    parser.add_argument("--skip-routed", action="store_true", default=SKIP_ROUTED)
    args = parser.parse_args()

    if not args.manifest:
        raise ValueError("Please set MANIFEST in the script or pass --manifest")
    if not args.checkpoint and not args.skip_routed:
        raise ValueError("Please set CHECKPOINT in the script or pass --checkpoint, unless --skip-routed is used")

    items = [normalize_item(x, Path(args.video_root), i) for i, x in enumerate(read_manifest(Path(args.manifest), args.num_samples))]
    report("=" * 88)
    report("MLVU + LLaVA-OneVision / CD-QALE 端到端基准测试")
    report("=" * 88)
    report(f"样本数: {len(items)} | baseline: {'off' if args.skip_baseline else 'on'} | routed: {'off' if args.skip_routed else 'on'}")
    report(f"LLaVA: {args.llava_model}")
    report(f"帧数: full={args.max_frames_full}, routed={args.max_frames_routed}; max_new_tokens={args.max_new_tokens}")
    report(f"VLM 输入: mode={args.vlm_input_mode}, frame_max_side={args.vlm_frame_max_side}")
    report(f"设备: router={args.router_device}, VLM={args.vlm_device}, device_map={args.vlm_device_map}, dtype={args.dtype}")

    processor, llava_model, load_info = load_llava(args.llava_model, args.vlm_device, args.dtype, args.vlm_device_map)
    vlm_input_device = load_info["input_device"]
    report("\n[初始化] LLaVA-OneVision")
    report(f"  processor 加载: {format_ms(load_info['processor_load_ms'])}")
    report(f"  模型权重加载: {format_ms(load_info['model_load_ms'])}")
    report(f"  VLM 初始化合计: {format_ms(load_info['vlm_load_ms'])}")
    report(f"  model device_map={load_info['device_map']}, input_device={vlm_input_device}")

    pipeline = None
    router_load_ms = 0.0
    if not args.skip_routed:
        t0 = now_ms()
        pipeline = CDQALEPipeline(checkpoint_path=args.checkpoint, device=args.router_device)
        router_load_ms = now_ms() - t0
        report("\n[初始化] CD-QALE 网络 A+B")
        report(f"  checkpoint: {args.checkpoint}")
        report(f"  网络 A+B 加载: {format_ms(router_load_ms)}")

    metadata: Dict[str, Any] = {
        "llava_model": args.llava_model,
        "num_samples": len(items),
        "max_frames_full": args.max_frames_full,
        "max_frames_routed": args.max_frames_routed,
        "max_new_tokens": args.max_new_tokens,
        "vlm_input_mode": args.vlm_input_mode,
        "vlm_frame_max_side": args.vlm_frame_max_side,
        "router_device": args.router_device,
        "vlm_device": args.vlm_device,
        "vlm_device_map": load_info["device_map"],
        "vlm_input_device": vlm_input_device,
        "load_timing_ms": {
            "llava_processor": load_info["processor_load_ms"],
            "llava_model_weights": load_info["model_load_ms"],
            "llava_total": load_info["vlm_load_ms"],
            "cd_qale_networks_a_b": router_load_ms,
        },
    }

    records: List[Dict[str, Any]] = []
    for idx, item in enumerate(items, 1):
        report("\n" + "─" * 88)
        report(f"[{idx}/{len(items)}] id={item['id']}")
        report(f"视频: {item['video']}")
        report(f"问题: {item['prompt']}")
        record: Dict[str, Any] = {
            "id": item["id"],
            "video": item["video"],
            "prompt": item["prompt"],
            "answer": item.get("answer"),
        }

        if not args.skip_baseline:
            t0 = now_ms()
            frames, decode_info = sample_video_frames(item["video"], args.max_frames_full)
            vlm_info = run_llava(
                processor, llava_model, frames, item["prompt"], vlm_input_device,
                args.max_new_tokens, args.vlm_input_mode, args.vlm_frame_max_side,
            )
            total_ms = now_ms() - t0
            record["baseline"] = {"decode": decode_info, "vlm": vlm_info, "total_ms": total_ms}
            report("  [Baseline: 全视频均匀采样 → VLM]")
            report(f"    视频解码/采样: {format_ms(decode_info['decode_ms'])} | 帧数={vlm_info['n_frames']}")
            report(f"    VLM processor:   {format_ms(vlm_info['preprocess_ms'])}")
            report(f"    VLM generate (ViT+LLM): {format_ms(vlm_info['generate_vit_llm_ms'])}")
            report(f"    VLM 输入: mode={vlm_info['input_mode']}, side={vlm_info['source_max_side']}→{vlm_info['input_max_side']}")
            report(f"    VLM token: {vlm_info['input_tokens']}/{vlm_info['context_limit_tokens'] or 'unknown'}")
            report(f"    baseline 合计:   {format_ms(total_ms)}")
            report(f"    峰值显存: {vlm_info['peak_vram_mb']:.1f} MB | RSS 增量: {vlm_info['rss_delta_mb']:.1f} MB")
            report(f"    回答: {vlm_info['answer']}")

        if not args.skip_routed:
            assert pipeline is not None
            t0 = now_ms()
            route_result, router_timing = route_with_ratio(
                pipeline, item["video"], item["prompt"], args.topk, args.topk_ratio, args.threshold
            )
            frames, decode_info = sample_video_frames(item["video"], args.max_frames_routed, selected_segments(route_result))
            vlm_info = run_llava(
                processor, llava_model, frames, item["prompt"], vlm_input_device,
                args.max_new_tokens, args.vlm_input_mode, args.vlm_frame_max_side,
            )
            total_ms = now_ms() - t0
            record["routed"] = {
                "router": route_to_dict(route_result, router_timing),
                "decode": decode_info,
                "vlm": vlm_info,
                "total_ms": total_ms,
            }
            report("  [CD-QALE: 码流解析 → 网络 A → 网络 B → 稀疏采样 → VLM]")
            parse_total_ms = route_result.t_parse_ms + router_timing["ratio_probe_parse_ms"]
            cache_state = "warm" if router_timing["feature_cache_hit_before"] else "cold"
            report(f"    码流解析: {format_ms(parse_total_ms)} | cache={cache_state}")
            report(f"    网络 A GOP 编码: {format_ms(route_result.t_encode_ms)}")
            report(f"    网络 B 文本/路由: {format_ms(route_result.t_route_ms)}")
            report(f"    A+B 路由墙钟合计: {format_ms(router_timing['route_wall_ms'])} | GOP={len(route_result.selected_gops)}/{route_result.n_total_gops} ({route_result.decode_ratio:.3f})")
            report(f"    选中 GOP: {[g.gop_idx for g in route_result.selected_gops]}")
            report(f"    视频解码/稀疏采样: {format_ms(decode_info['decode_ms'])} | 帧数={vlm_info['n_frames']}")
            report(f"    VLM processor:   {format_ms(vlm_info['preprocess_ms'])}")
            report(f"    VLM generate (ViT+LLM): {format_ms(vlm_info['generate_vit_llm_ms'])}")
            report(f"    VLM 输入: mode={vlm_info['input_mode']}, side={vlm_info['source_max_side']}→{vlm_info['input_max_side']}")
            report(f"    VLM token: {vlm_info['input_tokens']}/{vlm_info['context_limit_tokens'] or 'unknown'}")
            report(f"    routed 合计:     {format_ms(total_ms)}")
            report(f"    峰值显存: {vlm_info['peak_vram_mb']:.1f} MB | RSS 增量: {vlm_info['rss_delta_mb']:.1f} MB")
            report(f"    回答: {vlm_info['answer']}")

        if "baseline" in record and "routed" in record:
            base = float(record["baseline"]["total_ms"])
            routed = float(record["routed"]["total_ms"])
            record["comparison"] = {"speedup": base / routed if routed > 0 else 0.0, "saved_ms": base - routed}
            report("  [对比]")
            report(f"    端到端加速比: {record['comparison']['speedup']:.2f}x")
            report(f"    节省时间: {format_ms(record['comparison']['saved_ms'])}")

        records.append(record)
        write_json(Path(args.output_json), metadata, records)

    print_summary(records)
    report("\n" + "=" * 88)
    report(f"完成。详细 JSON: {args.output_json}")
    report("日志已作为可读实验报告输出；未生成 Markdown 文件。")


if __name__ == "__main__":
    main()