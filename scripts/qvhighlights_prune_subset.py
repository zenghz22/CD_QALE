#!/usr/bin/env python3
"""
Select a small QVHighlights subset from already-downloaded videos and prune extras.

Typical use when disk is limited:
  1. Read a QVHighlights JSONL annotation file.
  2. Select the first N unique `vid`s that already have a video file.
  3. Write a filtered JSONL containing only rows for selected videos.
  4. Optionally delete downloaded video files that are not in the selected subset.

The script is conservative by default: it only prints what would be deleted.
Pass both --delete-extra-videos and --yes to actually remove files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple


DEFAULT_EXTENSIONS = (".mp4", ".mkv", ".webm", ".mov", ".avi")


def read_jsonl(path: Path) -> List[dict]:
    """Read a JSONL file into a list of dictionaries."""
    items: List[dict] = []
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
            if "vid" not in item:
                raise ValueError(f"Missing 'vid' at {path}:{line_no}")
            items.append(item)
    return items


def write_jsonl(path: Path, items: Iterable[dict]) -> None:
    """Write dictionaries to JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def parse_extensions(raw: str) -> Tuple[str, ...]:
    """Parse comma-separated extensions and normalize them to lowercase."""
    exts = []
    for ext in raw.split(","):
        ext = ext.strip().lower()
        if not ext:
            continue
        if not ext.startswith("."):
            ext = "." + ext
        exts.append(ext)
    if not exts:
        raise ValueError("At least one video extension must be provided")
    return tuple(exts)


def iter_video_files(video_dir: Path, exts: Sequence[str], recursive: bool) -> Iterable[Path]:
    """Yield video files under video_dir with allowed suffixes."""
    pattern = "**/*" if recursive else "*"
    for path in video_dir.glob(pattern):
        if path.is_file() and path.suffix.lower() in exts:
            yield path


def build_video_map(video_dir: Path, exts: Sequence[str], recursive: bool) -> Dict[str, Path]:
    """
    Map file stem -> video path.

    QVHighlights videos should ideally be named `{vid}.mp4`, so the file stem is
    the annotation `vid`. If duplicate stems exist, the first path in sorted
    order is kept and later duplicates are ignored.
    """
    video_map: Dict[str, Path] = {}
    for path in sorted(iter_video_files(video_dir, exts, recursive)):
        video_map.setdefault(path.stem, path)
    return video_map


def select_vids_from_existing_videos(
    items: Sequence[dict],
    existing_vids: Set[str],
    max_videos: int,
) -> List[str]:
    """Select first max_videos unique JSONL vids that have downloaded video files."""
    selected: List[str] = []
    seen = set()
    for item in items:
        vid = str(item["vid"])
        if vid in seen:
            continue
        seen.add(vid)
        if vid not in existing_vids:
            continue
        selected.append(vid)
        if len(selected) >= max_videos:
            break
    return selected


def default_output_path(jsonl_path: Path, max_videos: int) -> Path:
    """Default filtered JSONL path next to the source JSONL."""
    return jsonl_path.with_name(f"{jsonl_path.stem}_first{max_videos}_existing.jsonl")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select first N existing QVHighlights videos and optionally delete extras."
    )
    parser.add_argument(
        "--jsonl",
        required=True,
        type=Path,
        help="Source QVHighlights JSONL, e.g. highlight_train_release.jsonl",
    )
    parser.add_argument(
        "--video-dir",
        required=True,
        type=Path,
        help="Directory containing downloaded videos named {vid}.mp4, etc.",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=None,
        help="Filtered JSONL output. Defaults to SOURCE_firstN_existing.jsonl",
    )
    parser.add_argument(
        "--keep-list",
        type=Path,
        default=None,
        help="Optional text file to write selected video ids, one per line.",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=100,
        help="Number of unique existing videos to keep.",
    )
    parser.add_argument(
        "--extensions",
        default=",".join(DEFAULT_EXTENSIONS),
        help="Comma-separated video extensions to consider.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search video-dir recursively.",
    )
    parser.add_argument(
        "--delete-extra-videos",
        action="store_true",
        help="Delete downloaded video files whose stems are not selected.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Required together with --delete-extra-videos to actually delete files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    jsonl_path = args.jsonl.expanduser().resolve()
    video_dir = args.video_dir.expanduser().resolve()
    output_jsonl = (
        args.output_jsonl.expanduser().resolve()
        if args.output_jsonl is not None
        else default_output_path(jsonl_path, args.max_videos).resolve()
    )
    keep_list = args.keep_list.expanduser().resolve() if args.keep_list else None
    exts = parse_extensions(args.extensions)

    if not jsonl_path.exists():
        raise FileNotFoundError(f"JSONL not found: {jsonl_path}")
    if not video_dir.exists():
        raise FileNotFoundError(f"Video directory not found: {video_dir}")
    if args.max_videos <= 0:
        raise ValueError("--max-videos must be positive")

    items = read_jsonl(jsonl_path)
    video_map = build_video_map(video_dir, exts, args.recursive)
    selected_vids = select_vids_from_existing_videos(
        items=items,
        existing_vids=set(video_map),
        max_videos=args.max_videos,
    )
    selected_set = set(selected_vids)
    filtered_items = [item for item in items if str(item["vid"]) in selected_set]

    extra_video_paths = [
        path for vid, path in sorted(video_map.items()) if vid not in selected_set
    ]

    print(f"Source JSONL: {jsonl_path}")
    print(f"Video dir: {video_dir}")
    print(f"Output JSONL: {output_jsonl}")
    print(f"Input JSON rows: {len(items)}")
    print(f"Downloaded video files found: {len(video_map)}")
    print(f"Selected videos: {len(selected_vids)} / requested {args.max_videos}")
    print(f"Filtered JSON rows: {len(filtered_items)}")
    print(f"Extra video files to delete: {len(extra_video_paths)}")

    if len(selected_vids) < args.max_videos:
        print(
            "\n[Warning] Fewer existing videos were selected than requested. "
            "Some early JSONL vids may not have matching downloaded files."
        )

    print("\nFirst selected vids:")
    for vid in selected_vids[:10]:
        print(f"  {vid} -> {video_map[vid]}")

    if extra_video_paths:
        print("\nFirst extra videos:")
        for path in extra_video_paths[:10]:
            print(f"  {path}")

    write_jsonl(output_jsonl, filtered_items)
    print(f"\nWrote filtered JSONL: {output_jsonl}")

    if keep_list is not None:
        keep_list.parent.mkdir(parents=True, exist_ok=True)
        keep_list.write_text("\n".join(selected_vids) + "\n", encoding="utf-8")
        print(f"Wrote keep-list: {keep_list}")

    if args.delete_extra_videos:
        if not args.yes:
            print(
                "\nDry run only: --delete-extra-videos was set but --yes was not. "
                "No files were deleted."
            )
            print("Re-run with --delete-extra-videos --yes to delete extra videos.")
            return

        deleted = 0
        for path in extra_video_paths:
            path.unlink()
            deleted += 1
        print(f"\nDeleted extra video files: {deleted}")
    else:
        print("\nDry run: no videos deleted. Add --delete-extra-videos --yes to prune extras.")


if __name__ == "__main__":
    main()
