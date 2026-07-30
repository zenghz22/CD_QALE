#!/usr/bin/env python3
"""
检查 motion-vector-extractor 的 I 帧 pts 是否可替代 FFprobe I 帧时间戳。

比较：
1. MV extractor 返回的 raw pts；
2. MV extractor 返回的 frame_idx；
3. frame_idx / fps；
4. get_video_pts_for_iframes() 返回的 FFprobe 秒级 PTS。

输出：
- pts_reuse_check.json
- 终端中的明确结论

结论类型：
- SAFE_DIRECT_REUSE
- CFR_FRAME_INDEX_REUSE
- TIMEBASE_CONVERSION_POSSIBLE
- NOT_SAFE_YET
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


# =============================================================================
# 用户配置
# =============================================================================

VIDEO_ROOT = Path(
    "/home/zenghanzhang/STC/data/mlvu_zhz_sample5/mlvu_zhz_sample5"
)

# 建议先只检查最长视频。
SINGLE_VIDEO: Path | None = Path(
    "/home/zenghanzhang/STC/data/mlvu_zhz_sample5/mlvu_zhz_sample5/movie101_16.mp4"
)

# SINGLE_VIDEO 为 None 时才生效。
NUM_SAMPLES = 1
RECURSIVE = False

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".avi",
    ".mov",
    ".webm",
    ".m4v",
}

# 判定 raw pts 已经是秒级时间戳的最大误差。
DIRECT_PTS_TOLERANCE_SEC = 1e-3

# 判定 frame_idx/fps 可近似替代 FFprobe PTS 的最大帧误差。
FRAME_INDEX_TOLERANCE_FRAMES = 1.5

PRINT_FIRST_N = 12
OUTPUT_JSON = Path("pts_reuse_check.json")


# =============================================================================
# 导入项目函数
# =============================================================================

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from data.bitstream_parser import (  # noqa: E402
    extract_motion_vectors,
    get_video_pts_for_iframes,
)


# =============================================================================
# 工具函数
# =============================================================================

def now_ms() -> float:
    return time.perf_counter() * 1000.0


def log(message: str = "") -> None:
    print(message, flush=True)


def list_videos(root: Path) -> list[Path]:
    iterator = root.rglob("*") if RECURSIVE else root.iterdir()

    return sorted(
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )


def get_video_metadata(video_path: Path) -> dict[str, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV 无法打开视频：{video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)

    cap.release()

    if fps <= 0:
        raise RuntimeError(f"无法获得有效 FPS：{video_path}")

    return {
        "fps": fps,
        "frame_count": frame_count,
        "duration_sec_estimate": frame_count / fps,
    }


def error_stats(error: np.ndarray) -> dict[str, float]:
    if error.size == 0:
        return {
            "mae": 0.0,
            "median_abs_error": 0.0,
            "max_abs_error": 0.0,
            "rmse": 0.0,
        }

    abs_error = np.abs(error)

    return {
        "mae": float(abs_error.mean()),
        "median_abs_error": float(np.median(abs_error)),
        "max_abs_error": float(abs_error.max()),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
    }


def affine_fit(
    source: np.ndarray,
    target: np.ndarray,
) -> dict[str, Any]:
    """
    拟合 target ~= scale * source + bias。

    若 raw pts 是 timebase tick，拟合残差很小但 scale 不为 1，
    则说明有潜力复用 raw pts，但线上实现仍须取得真实 timebase。
    """
    if len(source) < 2 or np.allclose(source, source[0]):
        return {
            "available": False,
            "scale": None,
            "bias": None,
            "residual_stats": None,
        }

    matrix = np.column_stack([source, np.ones_like(source)])
    scale, bias = np.linalg.lstsq(matrix, target, rcond=None)[0]

    residual = target - (scale * source + bias)

    return {
        "available": True,
        "scale": float(scale),
        "bias": float(bias),
        "residual_stats": error_stats(residual),
    }


def compare_video(video_path: Path) -> dict[str, Any]:
    metadata = get_video_metadata(video_path)
    fps = metadata["fps"]

    # -------------------------------------------------------------------------
    # 当前 MV extractor 路径
    # -------------------------------------------------------------------------
    t0 = now_ms()
    all_frames = extract_motion_vectors(str(video_path))
    mv_extract_ms = now_ms() - t0

    mv_iframes = [
        frame
        for frame in all_frames
        if str(frame.get("frame_type", "")).upper() == "I"
    ]

    mv_frame_idx = np.asarray(
        [float(frame["frame_idx"]) for frame in mv_iframes],
        dtype=np.float64,
    )
    mv_raw_pts = np.asarray(
        [float(frame["pts"]) for frame in mv_iframes],
        dtype=np.float64,
    )
    mv_frame_idx_sec = mv_frame_idx / fps

    # 当前 bitstream_parser.py 在 cap.read() 只有四元组返回时，
    # 会以 frame_idx 作为 pts 回退值。
    pts_is_frameidx_fallback = bool(
        len(mv_raw_pts) == len(mv_frame_idx)
        and np.allclose(mv_raw_pts, mv_frame_idx)
    )

    # -------------------------------------------------------------------------
    # 当前 FFprobe PTS 路径
    # -------------------------------------------------------------------------
    t0 = now_ms()
    ffprobe_pts_sec = np.asarray(
        get_video_pts_for_iframes(str(video_path)),
        dtype=np.float64,
    )
    ffprobe_pts_ms = now_ms() - t0

    count_mv = len(mv_iframes)
    count_ffprobe = len(ffprobe_pts_sec)
    matched = min(count_mv, count_ffprobe)

    if matched == 0:
        raise RuntimeError(
            f"没有可比较 I 帧：MV={count_mv}, FFprobe={count_ffprobe}"
        )

    raw_pts = mv_raw_pts[:matched]
    frame_idx_sec = mv_frame_idx_sec[:matched]
    ffprobe_sec = ffprobe_pts_sec[:matched]

    raw_direct_error = raw_pts - ffprobe_sec
    frame_idx_error_sec = frame_idx_sec - ffprobe_sec
    frame_idx_error_frames = frame_idx_error_sec * fps

    raw_fit = affine_fit(raw_pts, ffprobe_sec)

    counts_exact_match = count_mv == count_ffprobe
    raw_direct_stats = error_stats(raw_direct_error)
    frameidx_sec_stats = error_stats(frame_idx_error_sec)
    frameidx_frame_stats = error_stats(frame_idx_error_frames)

    # -------------------------------------------------------------------------
    # 自动判定
    # -------------------------------------------------------------------------
    if (
        counts_exact_match
        and not pts_is_frameidx_fallback
        and raw_direct_stats["max_abs_error"] <= DIRECT_PTS_TOLERANCE_SEC
    ):
        verdict = (
            "SAFE_DIRECT_REUSE：raw pts 与 FFprobe 秒级 PTS 直接对齐；"
            "可以考虑在 pipeline 中直接复用 MV extractor 的 I 帧 PTS。"
        )

    elif (
        counts_exact_match
        and frameidx_frame_stats["max_abs_error"]
        <= FRAME_INDEX_TOLERANCE_FRAMES
    ):
        verdict = (
            "CFR_FRAME_INDEX_REUSE：当前 pts 看起来是 frame_idx 回退值，"
            "但 frame_idx/fps 与 FFprobe 时间在约一帧误差内。"
            "仅适合确认所有目标视频均为 CFR 后使用。"
        )

    elif (
        counts_exact_match
        and raw_fit["available"]
        and raw_fit["residual_stats"]["max_abs_error"]
        <= DIRECT_PTS_TOLERANCE_SEC
    ):
        verdict = (
            "TIMEBASE_CONVERSION_POSSIBLE：raw pts 不是秒，但可线性映射到秒。"
            "后续应读取真实 stream timebase，而不是直接使用该拟合参数。"
        )

    else:
        verdict = (
            "NOT_SAFE_YET：当前 MV 路径 PTS 与 FFprobe PTS 未可靠对齐；"
            "暂不应删除 FFprobe PTS 读取。"
        )

    preview = []
    for index in range(min(PRINT_FIRST_N, matched)):
        preview.append(
            {
                "ordinal": index,
                "frame_idx": int(mv_frame_idx[index]),
                "raw_pts": float(mv_raw_pts[index]),
                "frame_idx_over_fps_sec": float(mv_frame_idx_sec[index]),
                "ffprobe_pts_sec": float(ffprobe_pts_sec[index]),
                "frame_idx_error_ms": float(
                    (mv_frame_idx_sec[index] - ffprobe_pts_sec[index]) * 1000.0
                ),
            }
        )

    return {
        "video": str(video_path),
        "metadata": metadata,
        "timing_ms": {
            "extract_motion_vectors": mv_extract_ms,
            "get_video_pts_for_iframes": ffprobe_pts_ms,
        },
        "counts": {
            "mv_iframes": count_mv,
            "ffprobe_iframes": count_ffprobe,
            "matched_iframes": matched,
            "exact_match": counts_exact_match,
        },
        "pts_is_frameidx_fallback": pts_is_frameidx_fallback,
        "comparison": {
            "raw_pts_as_seconds_vs_ffprobe": raw_direct_stats,
            "frameidx_over_fps_vs_ffprobe_seconds": frameidx_sec_stats,
            "frameidx_over_fps_vs_ffprobe_frames": frameidx_frame_stats,
            "raw_pts_affine_fit_to_ffprobe_seconds": raw_fit,
        },
        "verdict": verdict,
        "preview": preview,
    }


def print_result(result: dict[str, Any]) -> None:
    metadata = result["metadata"]
    timing = result["timing_ms"]
    counts = result["counts"]
    comparison = result["comparison"]

    log(f"视频: {result['video']}")
    log(
        f"FPS={metadata['fps']:.6f} | "
        f"frames={metadata['frame_count']:.0f} | "
        f"duration≈{metadata['duration_sec_estimate']:.3f}s"
    )
    log(
        f"MV extraction={timing['extract_motion_vectors'] / 1000.0:.3f}s | "
        f"FFprobe PTS={timing['get_video_pts_for_iframes'] / 1000.0:.3f}s"
    )
    log(
        f"I 帧数：MV={counts['mv_iframes']} | "
        f"FFprobe={counts['ffprobe_iframes']} | "
        f"exact_match={counts['exact_match']}"
    )
    log(f"raw pts 是否等于 frame_idx 回退值：{result['pts_is_frameidx_fallback']}")

    raw_stats = comparison["raw_pts_as_seconds_vs_ffprobe"]
    frame_stats = comparison["frameidx_over_fps_vs_ffprobe_seconds"]
    frame_frame_stats = comparison["frameidx_over_fps_vs_ffprobe_frames"]

    log(
        "raw pts 直接当秒："
        f"MAE={raw_stats['mae']:.6f}s | "
        f"max={raw_stats['max_abs_error']:.6f}s"
    )
    log(
        "frame_idx/fps："
        f"MAE={frame_stats['mae']:.6f}s | "
        f"max={frame_stats['max_abs_error']:.6f}s | "
        f"max_error={frame_frame_stats['max_abs_error']:.3f} frames"
    )

    affine = comparison["raw_pts_affine_fit_to_ffprobe_seconds"]
    if affine["available"]:
        residual = affine["residual_stats"]
        log(
            "raw pts 拟合："
            f"sec={affine['scale']:.12g}*raw_pts+{affine['bias']:.12g} | "
            f"max_residual={residual['max_abs_error']:.6f}s"
        )

    log(f"结论：{result['verdict']}")
    log("前几个 I 帧对比：")

    for row in result["preview"]:
        log(
            f"  #{row['ordinal']:02d} | "
            f"frame_idx={row['frame_idx']:6d} | "
            f"raw_pts={row['raw_pts']:12.6f} | "
            f"frame_idx/fps={row['frame_idx_over_fps_sec']:10.6f}s | "
            f"ffprobe={row['ffprobe_pts_sec']:10.6f}s | "
            f"diff={row['frame_idx_error_ms']:9.3f}ms"
        )


def main() -> None:
    if SINGLE_VIDEO is not None:
        videos = [SINGLE_VIDEO]
    else:
        videos = list_videos(VIDEO_ROOT)
        if NUM_SAMPLES > 0:
            videos = videos[:NUM_SAMPLES]

    if not videos:
        raise RuntimeError("没有待检查视频")

    results: list[dict[str, Any]] = []

    log("=" * 100)
    log("MV extractor PTS reuse check")
    log("=" * 100)

    for index, video_path in enumerate(videos, start=1):
        log("\n" + "─" * 100)
        log(f"[{index}/{len(videos)}]")

        try:
            result = compare_video(video_path)
            result["status"] = "ok"
            print_result(result)

        except Exception as exc:
            result = {
                "video": str(video_path),
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
            log(f"ERROR: {result['error']}")

        results.append(result)

        OUTPUT_JSON.write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    log("\n" + "=" * 100)
    log(f"JSON 已保存：{OUTPUT_JSON}")


if __name__ == "__main__":
    main()