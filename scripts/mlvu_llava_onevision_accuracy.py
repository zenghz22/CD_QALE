#!/usr/bin/env python3
"""Evaluate multiple-choice MLVU accuracy for uniform and CD-QALE sampling.

The three compared strategies use the same LLaVA-OneVision model and the same
multiple-choice prompt.  They differ only in the video frames supplied to the
VLM:

1. ``baseline_dense``: uniform sampling at ``DENSE_SAMPLE_FPS`` (0.5 fps).
2. ``baseline_sparse``: uniform sampling at ``SPARSE_SAMPLE_FPS`` (0.1 fps).
3. ``cdqale_routed``: route the top ``TOPK_RATIO`` GOPs, then sample within
   those segments with the same frame budget as ``baseline_sparse``.

The annotation format is a list (or a dict containing a list) of video items
with ``video_path`` and ``conversations``.  Each conversation must contain
``question``, ``choices``, ``answer``, and optionally ``question_type``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import os
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


# =============================================================================
# User configuration: edit these values instead of writing a long shell command.
# =============================================================================

ANNOTATION_JSON = "/home/zenghanzhang/cd_qale/dataset_MLVU/jsons/mlvu_zhz.json"
VIDEO_ROOT = "/home/zenghanzhang/cd_qale/dataset_MLVU/videos/"
CHECKPOINT = "/home/zenghanzhang/cd_qale/verify_qvhl_trainfull/checkpoints/router_epoch030.pt"
#LLAVA_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
LLAVA_MODEL = "llava-hf/llava-onevision-qwen2-7b-ov-hf"
OUTPUT_JSON = "mlvu_llava_onevision_accuracy.json"

# CUDA renumbers visible devices from zero.  Set the override to a physical GPU
# UUID (recommended, e.g. "GPU-...") or to an nvidia-smi index such as "1".
# An empty string preserves CUDA_VISIBLE_DEVICES supplied by the shell.  The
# PCI_BUS_ID order makes numeric indices agree with nvidia-smi on normal systems.
CUDA_DEVICE_ORDER_OVERRIDE = "PCI_BUS_ID"
CUDA_VISIBLE_DEVICES_OVERRIDE = "GPU-ea0ec4c5-625e-be0d-c5cf-9b18971e5e9c"

# <= 0 means all annotation videos/questions, respectively.
NUM_VIDEOS = 0
NUM_QUESTIONS = 0

# Sampling budgets.  The routed method uses the sparse budget so that it is a
# fair frame-budget comparison with baseline_sparse.
DENSE_SAMPLE_FPS = 0.2
SPARSE_SAMPLE_FPS = 0.04
TOPK_RATIO = 0.2
THRESHOLD = 0.0

MAX_NEW_TOKENS = 4
VLM_INPUT_MODE = "video"
VLM_FRAME_MAX_SIDE = 384
#ROUTER_DEVICE = "cuda:0"
#VLM_DEVICE = "cuda:0"
ROUTER_DEVICE = "cuda:0"
VLM_DEVICE = "cuda:0"
VLM_DEVICE_MAP = ""
DTYPE = "bfloat16"


# These variables must be applied before importing inference.pipeline, which
# imports torch and may initialize CUDA.  Changing visibility after that point
# is too late.
if CUDA_DEVICE_ORDER_OVERRIDE:
    os.environ["CUDA_DEVICE_ORDER"] = CUDA_DEVICE_ORDER_OVERRIDE
if CUDA_VISIBLE_DEVICES_OVERRIDE:
    os.environ["CUDA_VISIBLE_DEVICES"] = CUDA_VISIBLE_DEVICES_OVERRIDE


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference.pipeline import CDQALEPipeline
from scripts.mlvu_llava_onevision_benchmark import (
    infer_input_device,
    load_llava,
    now_ms,
    route_with_ratio,
    run_llava,
    sample_video_frames,
    selected_segments,
)


CHOICE_LETTERS = "ABCDEFGH"


def report(message: str = "") -> None:
    print(message, flush=True)


def query_nvidia_smi_gpu_indices() -> Dict[str, str]:
    """Return ``GPU UUID -> nvidia-smi physical index`` when NVML is available."""
    command = [
        "nvidia-smi",
        "--query-gpu=index,uuid",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {}

    mappings: Dict[str, str] = {}
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",", maxsplit=1)]
        if len(parts) == 2:
            physical_index, uuid = parts
            mappings[uuid] = physical_index
    return mappings


def report_cuda_mapping() -> None:
    """Log the logical CUDA devices and their nvidia-smi physical indices."""
    import torch

    report("[CUDA device mapping]")
    report(f"  CUDA_DEVICE_ORDER={os.environ.get('CUDA_DEVICE_ORDER')!r}")
    report(f"  CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
    if not torch.cuda.is_available():
        report("  CUDA is not available to PyTorch.")
        return

    physical_indices = query_nvidia_smi_gpu_indices()
    report(f"  PyTorch visible device count={torch.cuda.device_count()}")
    for logical_index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(logical_index)
        uuid = str(getattr(properties, "uuid", "unknown"))
        physical_index = physical_indices.get(uuid, "unknown")
        report(
            f"  logical cuda:{logical_index} -> nvidia-smi GPU {physical_index} | "
            f"name={properties.name!r} | uuid={uuid}"
        )


def unwrap_annotation_rows(value: Any) -> List[Dict[str, Any]]:
    """Accept a JSON list or common wrapper keys used by MLVU exports."""
    if isinstance(value, dict):
        for key in ("data", "items", "annotations", "examples"):
            if isinstance(value.get(key), list):
                value = value[key]
                break
    if not isinstance(value, list):
        raise ValueError("Annotation JSON must be a list or a dict containing a list.")
    if not all(isinstance(row, dict) for row in value):
        raise ValueError("Every annotation row must be a JSON object.")
    return value


def resolve_video_path(value: Any, video_root: Path) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else video_root / path


def answer_to_index(answer: Any, choices: Sequence[Any]) -> int:
    """Resolve either an answer text or an A-H answer letter to a choice index."""
    answer_text = str(answer).strip()
    if len(answer_text) == 1 and answer_text.upper() in CHOICE_LETTERS[:len(choices)]:
        return CHOICE_LETTERS.index(answer_text.upper())

    normalized_answer = normalize_text(answer_text)
    for index, choice in enumerate(choices):
        if normalize_text(str(choice)) == normalized_answer:
            return index
    raise ValueError(f"Answer {answer!r} is not present in choices={list(choices)!r}")


def flatten_mcq_annotations(
    rows: Iterable[Dict[str, Any]],
    video_root: Path,
    max_videos: int,
    max_questions: int,
) -> List[Dict[str, Any]]:
    """Flatten MLVU video/conversation annotations into one scored item per QA."""
    items: List[Dict[str, Any]] = []
    selected_rows = list(rows)[:max_videos] if max_videos > 0 else list(rows)

    for video_index, row in enumerate(selected_rows):
        video_value = row.get("video_path") or row.get("video") or row.get("path")
        if not video_value:
            raise ValueError(f"Video row #{video_index} has no video_path/video/path field.")
        video_path = resolve_video_path(video_value, video_root)
        if not video_path.exists():
            raise FileNotFoundError(f"Video does not exist: {video_path}")

        conversations = row.get("conversations")
        if not isinstance(conversations, list):
            raise ValueError(f"Video row #{video_index} has no conversations list.")

        for question_index, conversation in enumerate(conversations):
            choices = conversation.get("choices")
            if not isinstance(choices, list) or not 2 <= len(choices) <= len(CHOICE_LETTERS):
                continue
            if "question" not in conversation or "answer" not in conversation:
                continue

            gold_index = answer_to_index(conversation["answer"], choices)
            items.append(
                {
                    "id": f"{row.get('video_id', video_path.stem)}:{question_index}",
                    "video_id": str(row.get("video_id", video_path.stem)),
                    "video_path": str(video_path),
                    "duration_sec": row.get("duration"),
                    "question": str(conversation["question"]),
                    "choices": [str(choice) for choice in choices],
                    "gold_answer": str(conversation["answer"]),
                    "gold_index": gold_index,
                    "gold_letter": CHOICE_LETTERS[gold_index],
                    "question_type": str(conversation.get("question_type", "unknown")),
                }
            )
            if max_questions > 0 and len(items) >= max_questions:
                return items
    return items


def build_multiple_choice_prompt(question: str, choices: Sequence[str]) -> str:
    if not 2 <= len(choices) <= len(CHOICE_LETTERS):
        raise ValueError(f"Expected 2-{len(CHOICE_LETTERS)} choices, got {len(choices)}")
    formatted_choices = "\n".join(
        f"({CHOICE_LETTERS[index]}) {choice}"
        for index, choice in enumerate(choices)
    )
    return (
        "You are given a video and a multiple-choice question.\n\n"
        f"Question:\n{question}\n\n"
        f"Options:\n{formatted_choices}\n\n"
        "Select the single best answer based only on the video. "
        f"Reply with only one uppercase option letter: "
        f"{', '.join(CHOICE_LETTERS[:len(choices)])}. "
        "Do not provide any explanation."
    )


def normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def parse_choice_prediction(raw_answer: str, choices: Sequence[str]) -> Tuple[Optional[int], str]:
    """Return ``(choice_index, parser_status)`` without guessing ambiguous text."""
    valid_letters = CHOICE_LETTERS[:len(choices)]
    answer = raw_answer.strip()

    # Strongest cases: A, (A), or [A].
    direct = re.fullmatch(r"[\s\(\[\{]*([A-H])[\s\)\]\}\.!]*", answer, re.IGNORECASE)
    if direct and direct.group(1).upper() in valid_letters:
        return valid_letters.index(direct.group(1).upper()), "letter_direct"

    # Common deterministic answer wording, including accidental assistant headers.
    explicit = re.search(
        r"(?i)\b(?:assistant|answer|option|choice)\b\s*(?:is|:|-)?\s*[\(\[]?([A-H])\b",
        answer,
    )
    if explicit and explicit.group(1).upper() in valid_letters:
        return valid_letters.index(explicit.group(1).upper()), "letter_explicit"

    # A single standalone valid letter is safe; multiple letters are ambiguous.
    letters = re.findall(r"\b([A-H])\b", answer, flags=re.IGNORECASE)
    valid_found = [letter.upper() for letter in letters if letter.upper() in valid_letters]
    if len(valid_found) == 1:
        return valid_letters.index(valid_found[0]), "letter_standalone"

    # Conservative text fallback.  It only accepts a complete choice text or an
    # unambiguous 'answer is <choice>' ending, never arbitrary substring matches.
    normalized = normalize_text(answer)
    for index, choice in enumerate(choices):
        choice_normalized = normalize_text(choice)
        if normalized == choice_normalized:
            return index, "choice_text_exact"
        if normalized in (
            f"answer is {choice_normalized}",
            f"the answer is {choice_normalized}",
            f"option {choice_normalized}",
        ):
            return index, "choice_text_explicit"

    return None, "unparsed"


def get_duration_and_budget(
    video_path: str,
    annotated_duration: Any,
    sample_fps: float,
) -> Tuple[float, int]:
    """Use annotation duration when valid; otherwise probe the video cheaply."""
    try:
        duration_sec = float(annotated_duration)
    except (TypeError, ValueError):
        duration_sec = 0.0

    if duration_sec <= 0:
        import cv2

        cap = cv2.VideoCapture(video_path)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        if fps <= 0 or frame_count <= 0:
            raise RuntimeError(f"Unable to determine duration: {video_path}")
        duration_sec = frame_count / fps

    return duration_sec, max(1, int(np.ceil(duration_sec * sample_fps)))


def score_strategy(
    name: str,
    frames: Sequence[Any],
    item: Dict[str, Any],
    processor: Any,
    model: Any,
    vlm_input_device: str,
) -> Dict[str, Any]:
    prompt = build_multiple_choice_prompt(item["question"], item["choices"])
    vlm_result = run_llava(
        processor,
        model,
        frames,
        prompt,
        vlm_input_device,
        MAX_NEW_TOKENS,
        VLM_INPUT_MODE,
        VLM_FRAME_MAX_SIDE,
    )
    predicted_index, parse_status = parse_choice_prediction(
        vlm_result["answer"],
        item["choices"],
    )
    return {
        "strategy": name,
        "raw_model_output": vlm_result["answer"],
        "predicted_index": predicted_index,
        "predicted_letter": (
            CHOICE_LETTERS[predicted_index] if predicted_index is not None else None
        ),
        "parse_status": parse_status,
        "is_correct": predicted_index == item["gold_index"],
        "n_frames": vlm_result["n_frames"],
        "timing_ms": {
            "processor": vlm_result["preprocess_ms"],
            "vit_llm": vlm_result["generate_vit_llm_ms"],
            "vlm_total": vlm_result["vlm_ms"],
        },
    }


def summarize(records: Sequence[Dict[str, Any]]) -> None:
    successful = [record for record in records if record.get("status") == "ok"]
    if not successful:
        report("没有可汇总的成功样本。")
        return

    report("\n" + "=" * 96)
    report("[Accuracy summary]")
    for strategy in ("baseline_dense", "baseline_sparse", "cdqale_routed"):
        rows = [record["strategies"][strategy] for record in successful]
        correct = sum(bool(row["is_correct"]) for row in rows)
        parsed = sum(row["predicted_index"] is not None for row in rows)
        report(
            f"  {strategy}: accuracy={correct}/{len(rows)}={correct / len(rows):.4f} | "
            f"parsed={parsed}/{len(rows)} | "
            f"frames={np.mean([row['n_frames'] for row in rows]):.1f} | "
            f"VLM={np.mean([row['timing_ms']['vlm_total'] for row in rows]):.1f} ms"
        )

        by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for record, row in zip(successful, rows):
            by_type[record["question_type"]].append(row)
        for question_type, typed_rows in sorted(by_type.items()):
            typed_correct = sum(bool(row["is_correct"]) for row in typed_rows)
            report(
                f"    - {question_type}: {typed_correct}/{len(typed_rows)}="
                f"{typed_correct / len(typed_rows):.4f}"
            )


def main() -> None:
    global MAX_NEW_TOKENS, VLM_INPUT_MODE, VLM_FRAME_MAX_SIDE

    parser = argparse.ArgumentParser(
        description="MLVU multiple-choice accuracy: uniform sampling vs CD-QALE routing."
    )
    parser.add_argument("--annotations", default=ANNOTATION_JSON)
    parser.add_argument("--video-root", default=VIDEO_ROOT)
    parser.add_argument("--checkpoint", default=CHECKPOINT)
    parser.add_argument("--output-json", default=OUTPUT_JSON)
    parser.add_argument("--num-videos", type=int, default=NUM_VIDEOS)
    parser.add_argument("--num-questions", type=int, default=NUM_QUESTIONS)
    parser.add_argument("--dense-sample-fps", type=float, default=DENSE_SAMPLE_FPS)
    parser.add_argument("--sparse-sample-fps", type=float, default=SPARSE_SAMPLE_FPS)
    parser.add_argument("--topk-ratio", type=float, default=TOPK_RATIO)
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--llava-model", default=LLAVA_MODEL)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--vlm-input-mode", choices=("video", "images"), default=VLM_INPUT_MODE)
    parser.add_argument("--vlm-frame-max-side", type=int, default=VLM_FRAME_MAX_SIDE)
    parser.add_argument("--router-device", default=ROUTER_DEVICE)
    parser.add_argument("--vlm-device", default=VLM_DEVICE)
    parser.add_argument("--vlm-device-map", default=VLM_DEVICE_MAP)
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default=DTYPE)
    args = parser.parse_args()

    if not args.annotations or not args.checkpoint:
        raise ValueError("Set ANNOTATION_JSON and CHECKPOINT in this script (or pass CLI overrides).")
    if args.dense_sample_fps <= 0 or args.sparse_sample_fps <= 0:
        raise ValueError("Sample FPS values must be positive.")
    if not 0 < args.topk_ratio <= 1:
        raise ValueError("topk_ratio must be in (0, 1].")

    # Keep helper functions configurable via the concise script constants above.
    MAX_NEW_TOKENS = args.max_new_tokens
    VLM_INPUT_MODE = args.vlm_input_mode
    VLM_FRAME_MAX_SIDE = args.vlm_frame_max_side

    annotation_path = Path(args.annotations)
    rows = unwrap_annotation_rows(json.loads(annotation_path.read_text(encoding="utf-8-sig")))
    items = flatten_mcq_annotations(
        rows,
        Path(args.video_root),
        args.num_videos,
        args.num_questions,
    )
    if not items:
        raise RuntimeError("No multiple-choice questions were found in the annotations.")

    report("=" * 96)
    report("MLVU multiple-choice accuracy: dense uniform vs sparse uniform vs CD-QALE")
    report(f"questions={len(items)} | dense={args.dense_sample_fps:g} fps | sparse={args.sparse_sample_fps:g} fps")
    report(f"router: topk_ratio={args.topk_ratio:.3f}, threshold={args.threshold:.3f}")
    report(f"model={args.llava_model} | max_new_tokens={args.max_new_tokens}")
    report_cuda_mapping()

    processor, model, load_info = load_llava(
        args.llava_model,
        args.vlm_device,
        args.dtype,
        args.vlm_device_map,
    )
    vlm_input_device = load_info["input_device"]
    pipeline = CDQALEPipeline(checkpoint_path=args.checkpoint, device=args.router_device)

    records: List[Dict[str, Any]] = []
    output_path = Path(args.output_json)
    for item_index, item in enumerate(items, start=1):
        report("\n" + "-" * 96)
        report(f"[{item_index}/{len(items)}] {item['id']} | type={item['question_type']}")
        report(f"Q: {item['question']}")

        record: Dict[str, Any] = {**item, "status": "ok", "strategies": {}}
        try:
            duration_sec, dense_budget = get_duration_and_budget(
                item["video_path"], item["duration_sec"], args.dense_sample_fps
            )
            _, sparse_budget = get_duration_and_budget(
                item["video_path"], item["duration_sec"], args.sparse_sample_fps
            )
            record["duration_sec"] = duration_sec
            record["frame_budget"] = {"baseline_dense": dense_budget, "sparse_and_routed": sparse_budget}

            dense_frames, dense_decode = sample_video_frames(item["video_path"], dense_budget)
            dense_result = score_strategy(
                "baseline_dense", dense_frames, item, processor, model, vlm_input_device
            )
            dense_result["decode"] = dense_decode
            record["strategies"]["baseline_dense"] = dense_result

            sparse_frames, sparse_decode = sample_video_frames(item["video_path"], sparse_budget)
            sparse_result = score_strategy(
                "baseline_sparse", sparse_frames, item, processor, model, vlm_input_device
            )
            sparse_result["decode"] = sparse_decode
            record["strategies"]["baseline_sparse"] = sparse_result

            route_result, router_timing = route_with_ratio(
                pipeline,
                item["video_path"],
                item["question"],
                topk=0,
                topk_ratio=args.topk_ratio,
                threshold=args.threshold,
            )
            routed_frames, routed_decode = sample_video_frames(
                item["video_path"], sparse_budget, selected_segments(route_result)
            )
            routed_result = score_strategy(
                "cdqale_routed", routed_frames, item, processor, model, vlm_input_device
            )
            routed_result["decode"] = routed_decode
            routed_result["router"] = {
                "selected_gops": len(route_result.selected_gops),
                "total_gops": route_result.n_total_gops,
                "decode_ratio_gop": route_result.decode_ratio,
                "parse_ms": route_result.t_parse_ms + router_timing["ratio_probe_parse_ms"],
                "encode_ms": route_result.t_encode_ms,
                "route_ms": route_result.t_route_ms,
                "feature_cache_hit_before": router_timing["feature_cache_hit_before"],
            }
            record["strategies"]["cdqale_routed"] = routed_result

            for strategy_name, result in record["strategies"].items():
                report(
                    f"  {strategy_name}: pred={result['predicted_letter']!r}, "
                    f"gold={item['gold_letter']}, correct={result['is_correct']}, "
                    f"parse={result['parse_status']}, frames={result['n_frames']}, "
                    f"raw={result['raw_model_output']!r}"
                )
        except Exception as exc:
            record["status"] = "error"
            record["error"] = f"{type(exc).__name__}: {exc}"
            report(f"  ERROR: {record['error']}")

        records.append(record)
        output_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    summarize(records)
    report(f"\nDetailed JSON: {output_path}")


if __name__ == "__main__":
    main()