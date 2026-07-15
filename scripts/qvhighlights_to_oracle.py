#!/usr/bin/env python3
"""
Convert QVHighlights JSONL annotations to CD-QALE router Oracle labels.

Expected QVHighlights fields per JSONL item:
  - vid: video id, usually "{youtube_id}_{start_sec}_{end_sec}"
  - qid: query id
  - query: natural-language query
  - duration: clip duration in seconds
  - relevant_windows: list of [start_sec, end_sec] windows
  - relevant_clip_ids: list of 2-second clip indices with saliency annotations
  - saliency_scores: list of annotator-score lists aligned with relevant_clip_ids

Output is a JSON list consumable by data.dataset.RouterDataset:
  - video_id
  - query
  - query_tokens
  - positive_gops
  - soft_labels
  - n_gops

Extra source/debug fields are preserved; RouterDataset ignores unknown keys.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import h5py
import numpy as np


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


sys.path.insert(0, str(_repo_root()))

from data.dataset import load_gop_features  # noqa: E402


Window = Tuple[float, float]


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read a JSONL file into a list of dictionaries."""
    items: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"Expected dict at {path}:{line_no}, got {type(item)!r}")
            items.append(item)
    return items


def first_unique_vids(items: Iterable[Dict[str, Any]], max_videos: int) -> List[str]:
    """Return the first max_videos unique QVHighlights video ids in file order."""
    vids: List[str] = []
    seen = set()
    for item in items:
        vid = item.get("vid")
        if not vid or vid in seen:
            continue
        seen.add(vid)
        vids.append(str(vid))
        if len(vids) >= max_videos:
            break
    return vids


def normalize_windows(raw_windows: Sequence[Sequence[float]]) -> List[Window]:
    """Validate and normalize [start, end] windows."""
    windows: List[Window] = []
    for raw in raw_windows:
        if len(raw) != 2:
            raise ValueError(f"Invalid window {raw!r}; expected [start, end]")
        start, end = float(raw[0]), float(raw[1])
        if end < start:
            start, end = end, start
        if end > start:
            windows.append((start, end))
    return windows


def overlap_duration(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """Duration of intersection between two half-open time intervals."""
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def compute_window_labels(
    start_secs: np.ndarray,
    end_secs: np.ndarray,
    relevant_windows: Sequence[Window],
) -> np.ndarray:
    """GOP soft labels from overlap with annotated relevant windows."""
    n_gops = len(start_secs)
    labels = np.zeros(n_gops, dtype=np.float32)

    for gop_idx in range(n_gops):
        gop_start = float(start_secs[gop_idx])
        gop_end = float(end_secs[gop_idx])
        gop_duration = max(gop_end - gop_start, 1e-6)

        best = 0.0
        for win_start, win_end in relevant_windows:
            overlap = overlap_duration(gop_start, gop_end, win_start, win_end)
            best = max(best, overlap / gop_duration)
        labels[gop_idx] = best

    return labels


def compute_saliency_labels(
    start_secs: np.ndarray,
    end_secs: np.ndarray,
    relevant_clip_ids: Sequence[int],
    saliency_scores: Sequence[Sequence[float]],
    clip_duration: float,
) -> np.ndarray:
    """GOP soft labels from QVHighlights clip-level saliency scores."""
    n_gops = len(start_secs)
    labels = np.zeros(n_gops, dtype=np.float32)

    if not relevant_clip_ids or not saliency_scores:
        return labels

    if len(relevant_clip_ids) != len(saliency_scores):
        raise ValueError(
            "relevant_clip_ids and saliency_scores must have the same length: "
            f"{len(relevant_clip_ids)} != {len(saliency_scores)}"
        )

    for clip_id, annotator_scores in zip(relevant_clip_ids, saliency_scores):
        if not annotator_scores:
            continue

        clip_id_int = int(clip_id)
        clip_start = clip_id_int * clip_duration
        clip_end = clip_start + clip_duration

        # QVHighlights saliency scores are 0..4 from multiple annotators.
        score = float(np.mean(np.asarray(annotator_scores, dtype=np.float32))) / 4.0
        score = float(np.clip(score, 0.0, 1.0))

        for gop_idx in range(n_gops):
            gop_start = float(start_secs[gop_idx])
            gop_end = float(end_secs[gop_idx])
            gop_duration = max(gop_end - gop_start, 1e-6)
            overlap = overlap_duration(gop_start, gop_end, clip_start, clip_end)
            if overlap <= 0:
                continue
            # Weight saliency by how much of the GOP is covered by this 2s clip.
            labels[gop_idx] = max(labels[gop_idx], score * (overlap / gop_duration))

    return labels


def fallback_positive_gop(
    start_secs: np.ndarray,
    end_secs: np.ndarray,
    relevant_windows: Sequence[Window],
) -> int:
    """Pick nearest GOP center when timestamp overlap finds no positives."""
    if relevant_windows:
        target_center = 0.5 * (relevant_windows[0][0] + relevant_windows[0][1])
    else:
        target_center = 0.5 * (float(start_secs[0]) + float(end_secs[-1]))
    centers = 0.5 * (start_secs + end_secs)
    return int(np.argmin(np.abs(centers - target_center)))


def tokenize_query(query: str) -> List[int]:
    """Tokenize query with OpenAI CLIP into a length-77 token id list."""
    import clip

    return clip.tokenize([query], truncate=True)[0].tolist()


def convert_item(
    item: Dict[str, Any],
    feature_dir: Path,
    clip_duration: float,
    include_source_fields: bool,
) -> Dict[str, Any]:
    """Convert a single QVHighlights annotation item."""
    vid = str(item["vid"])
    query = str(item["query"])
    feat_path = feature_dir / f"{vid}.h5"

    feats = load_gop_features(str(feat_path))
    start_secs = feats["start_secs"]
    end_secs = feats["end_secs"]
    n_gops = int(len(start_secs))

    raw_windows = item.get("relevant_windows", [])
    relevant_windows = normalize_windows(raw_windows)

    window_labels = compute_window_labels(start_secs, end_secs, relevant_windows)
    saliency_labels = compute_saliency_labels(
        start_secs=start_secs,
        end_secs=end_secs,
        relevant_clip_ids=item.get("relevant_clip_ids", []),
        saliency_scores=item.get("saliency_scores", []),
        clip_duration=clip_duration,
    )

    soft_labels = np.maximum(window_labels, saliency_labels).astype(np.float32)
    positive_gops = np.where(soft_labels > 0.0)[0].astype(int).tolist()

    if not positive_gops:
        nearest = fallback_positive_gop(start_secs, end_secs, relevant_windows)
        positive_gops = [nearest]
        soft_labels[nearest] = 1.0

    oracle_item: Dict[str, Any] = {
        "video_id": vid,
        "query": query,
        "query_tokens": tokenize_query(query),
        "positive_gops": positive_gops,
        "soft_labels": soft_labels.astype(float).tolist(),
        "n_gops": n_gops,
    }

    if include_source_fields:
        oracle_item.update(
            {
                "source": "qvhighlights",
                "qid": item.get("qid"),
                "duration": item.get("duration"),
                "relevant_windows": raw_windows,
                "relevant_clip_ids": item.get("relevant_clip_ids", []),
                "saliency_scores": item.get("saliency_scores", []),
            }
        )

    return oracle_item


def validate_oracle_item(item: Dict[str, Any]) -> None:
    """Basic validation for one CD-QALE Oracle label item."""
    n_gops = int(item["n_gops"])
    if len(item["query_tokens"]) != 77:
        raise ValueError(f"{item['video_id']} query_tokens length is not 77")
    if len(item["soft_labels"]) != n_gops:
        raise ValueError(
            f"{item['video_id']} soft_labels length {len(item['soft_labels'])} != n_gops {n_gops}"
        )
    if not item["positive_gops"]:
        raise ValueError(f"{item['video_id']} has no positive_gops")
    for idx in item["positive_gops"]:
        if not 0 <= int(idx) < n_gops:
            raise ValueError(f"{item['video_id']} positive GOP {idx} out of range 0..{n_gops - 1}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert QVHighlights JSONL annotations to CD-QALE oracle_labels.json"
    )
    parser.add_argument(
        "--jsonl",
        required=True,
        type=Path,
        help="Path to QVHighlights JSONL, e.g. highlight_train_release.jsonl",
    )
    parser.add_argument(
        "--data-root",
        required=True,
        type=Path,
        help="Verification data root containing features/ and where oracle_labels.json is saved",
    )
    parser.add_argument(
        "--feature-dir",
        type=Path,
        default=None,
        help="Feature directory. Defaults to DATA_ROOT/features",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON file. Defaults to DATA_ROOT/oracle_labels.json",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=100,
        help="Use annotations from the first N unique videos in JSONL order",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Optional cap on number of output query samples; 0 means no cap",
    )
    parser.add_argument(
        "--clip-duration",
        type=float,
        default=2.0,
        help="QVHighlights saliency clip duration in seconds",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle output labels before saving; useful because RouterDataset splits by order",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used when --shuffle is set",
    )
    parser.add_argument(
        "--skip-missing-features",
        action="store_true",
        help="Skip items whose feature h5 is missing instead of failing",
    )
    parser.add_argument(
        "--no-source-fields",
        action="store_true",
        help="Do not include qid/duration/relevant_windows debug fields in output",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    jsonl_path = args.jsonl.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    feature_dir = (
        args.feature_dir.expanduser().resolve()
        if args.feature_dir is not None
        else data_root / "features"
    )
    output_path = (
        args.output.expanduser().resolve()
        if args.output is not None
        else data_root / "oracle_labels.json"
    )

    if not jsonl_path.exists():
        raise FileNotFoundError(f"JSONL not found: {jsonl_path}")
    if not feature_dir.exists():
        raise FileNotFoundError(f"Feature directory not found: {feature_dir}")
    if args.max_videos <= 0:
        raise ValueError("--max-videos must be positive")

    items = read_jsonl(jsonl_path)
    selected_vids = set(first_unique_vids(items, args.max_videos))
    selected_items = [item for item in items if item.get("vid") in selected_vids]

    if args.max_samples > 0:
        selected_items = selected_items[: args.max_samples]

    print(f"JSONL: {jsonl_path}")
    print(f"Feature dir: {feature_dir}")
    print(f"Output: {output_path}")
    print(f"Input rows: {len(items)}")
    print(f"Selected unique videos: {len(selected_vids)}")
    print(f"Selected query samples before feature filtering: {len(selected_items)}")

    labels: List[Dict[str, Any]] = []
    missing_features: List[str] = []

    for idx, item in enumerate(selected_items, start=1):
        vid = str(item.get("vid", ""))
        feat_path = feature_dir / f"{vid}.h5"
        if not feat_path.exists():
            missing_features.append(vid)
            if args.skip_missing_features:
                continue
            raise FileNotFoundError(
                f"Missing feature file for vid={vid}: {feat_path}. "
                "Run Step 1 first, or use --skip-missing-features."
            )

        label = convert_item(
            item=item,
            feature_dir=feature_dir,
            clip_duration=args.clip_duration,
            include_source_fields=not args.no_source_fields,
        )
        validate_oracle_item(label)
        labels.append(label)

        if idx <= 5 or idx % 50 == 0:
            print(
                f"[{idx}/{len(selected_items)}] vid={vid} "
                f"n_gops={label['n_gops']} positives={len(label['positive_gops'])}"
            )

    if args.shuffle:
        rng = random.Random(args.seed)
        rng.shuffle(labels)

    if not labels:
        raise RuntimeError("No labels were generated")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)

    unique_out_vids = len({label["video_id"] for label in labels})
    avg_pos = float(np.mean([len(label["positive_gops"]) for label in labels]))
    avg_gops = float(np.mean([label["n_gops"] for label in labels]))

    print("\nDone.")
    print(f"Generated labels: {len(labels)}")
    print(f"Output unique videos: {unique_out_vids}")
    print(f"Average n_gops: {avg_gops:.2f}")
    print(f"Average positive_gops per query: {avg_pos:.2f}")
    print(f"Missing feature vids: {len(set(missing_features))}")
    print(f"Saved to: {output_path}")

    # Quick load check for JSON validity and HDF5 compatibility.
    first = labels[0]
    first_feat = feature_dir / f"{first['video_id']}.h5"
    with h5py.File(first_feat, "r") as f:
        print(f"Sanity check first feature file n_gops={f.attrs.get('n_gops')}")


if __name__ == "__main__":
    main()