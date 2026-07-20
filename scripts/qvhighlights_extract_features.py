#!/usr/bin/env python3
"""Extract CD-QALE GOP features for a QVHighlights JSONL split.

This script reads QVHighlights JSONL rows, selects the first N unique `vid`
values that have a matching video file, and writes one HDF5 feature file per
video under DATA_ROOT/features. It is intended as step 1 of an end-to-end
QVHighlights training run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, List


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


sys.path.insert(0, str(repo_root()))

from data.bitstream_parser import extract_video_features  # noqa: E402
from data.dataset import save_gop_features  # noqa: E402

VIDEO_SUFFIXES = (".mp4", ".mkv", ".webm", ".mov", ".avi")


def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"Expected object at {path}:{line_no}")
            yield item


def find_video(video_dir: Path, vid: str) -> Path | None:
    for suffix in VIDEO_SUFFIXES:
        candidate = video_dir / f"{vid}{suffix}"
        if candidate.exists():
            return candidate
    matches = sorted(video_dir.glob(f"{vid}.*"))
    return matches[0] if matches else None


def select_vids(jsonl: Path, video_dir: Path, max_videos: int) -> List[str]:
    selected: List[str] = []
    seen = set()
    missing = 0
    for item in iter_jsonl(jsonl):
        vid = str(item.get("vid", ""))
        if not vid or vid in seen:
            continue
        seen.add(vid)
        if find_video(video_dir, vid) is None:
            missing += 1
            continue
        selected.append(vid)
        if max_videos > 0 and len(selected) >= max_videos:
            break
    print(f"Selected videos: {len(selected)}; missing skipped: {missing}")
    return selected


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract CD-QALE features for QVHighlights videos")
    p.add_argument("--jsonl", type=Path, required=True, help="QVHighlights JSONL split")
    p.add_argument("--video-dir", type=Path, required=True, help="Directory containing raw videos named <vid>.mp4 etc.")
    p.add_argument("--data-root", type=Path, required=True, help="Output data root; features go to DATA_ROOT/features")
    p.add_argument("--max-videos", type=int, default=100, help="First N unique videos to process; <=0 means all available")
    p.add_argument("--overwrite", action="store_true", help="Re-extract even if the .h5 already exists")
    p.add_argument("--verbose", action="store_true", help="Print parser details per video")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    jsonl = args.jsonl.expanduser().resolve()
    video_dir = args.video_dir.expanduser().resolve()
    feature_dir = args.data_root.expanduser().resolve() / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)

    if not jsonl.exists():
        raise FileNotFoundError(f"JSONL not found: {jsonl}")
    if not video_dir.exists():
        raise FileNotFoundError(f"Video directory not found: {video_dir}")

    vids = select_vids(jsonl, video_dir, args.max_videos)
    if not vids:
        raise RuntimeError("No matching videos were selected")

    ok = 0
    failed: list[tuple[str, str]] = []
    for idx, vid in enumerate(vids, 1):
        video_path = find_video(video_dir, vid)
        assert video_path is not None
        out_path = feature_dir / f"{vid}.h5"
        if out_path.exists() and not args.overwrite:
            print(f"[{idx}/{len(vids)}] skip existing {out_path.name}")
            ok += 1
            continue
        print(f"[{idx}/{len(vids)}] extracting {vid} from {video_path.name}")
        try:
            features = extract_video_features(str(video_path), verbose=args.verbose)
            if not features:
                raise RuntimeError("extract_video_features returned no GOPs")
            save_gop_features(features, str(out_path))
            print(f"  -> {len(features)} GOPs saved to {out_path}")
            ok += 1
        except Exception as exc:  # keep long runs alive and summarize failures
            failed.append((vid, repr(exc)))
            print(f"  !! failed {vid}: {exc}")

    print("\nFeature extraction summary")
    print(f"  requested: {len(vids)}")
    print(f"  succeeded/existing: {ok}")
    print(f"  failed: {len(failed)}")
    if failed:
        for vid, err in failed[:20]:
            print(f"    {vid}: {err}")
        raise RuntimeError("Some videos failed; inspect the summary above")


if __name__ == "__main__":
    main()
