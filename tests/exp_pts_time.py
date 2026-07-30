#!/usr/bin/env python3
"""
验证 motion-vector-extractor 的 I 帧 PTS 是否可替代 FFprobe 的 I 帧时间戳。

对每个视频比较四类序列：
1. MV extractor 返回的 raw pts；
2. MV extractor 中 I 帧的 frame_idx；
3. frame_idx / fps 推导出的秒级时间；
4. FFprobe get_video_pts_for_iframes() 返回的秒级时间。

输出：
- pts_reuse_check.json
- 终端中的逐视频判断

建议先只测 1 个长视频，因为：
- extract_motion_vectors() 可能很慢；
- get_video_pts_for_iframes() 也可能很慢。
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

# <= 0 表示全部视频。建议先设为 1。
NUM_SAMPLES = -1

# 若想指定某个视频，填写完整路径；否则保持 None。
SINGLE_VIDEO = None

RECURSIVE = False

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".avi",
    ".mov",
    ".webm",
    ".m4v",
}

# 判定时间对齐的误差阈值，单位：秒。
# 对 CFR 视频，1 帧误差通常约为 1 / fps。
DIRECT_PTS_TOLERANCE_SEC = 1e-3
FRAME_INDEX_TOLERANCE_FRAMES = 1.5

# 每个视频打印前几个 I 帧的具体对比。
PRINT_FIRST_N = 10

OUTPUT_JSON = Path("pts_reuse_check.json")


# =============================================================================
# 项目导入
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
    if not root.exists():
        raise FileNotFoundError(f"VIDEO_ROOT 不存在：{root}")

    iterator = root.rglob("*") if RECURSIVE else root.iterdir()

    return sorted(
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )


def video_metadata(video_path: Path) -> dict[str, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV 无法打开视频：{video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    duration_sec = frame_count / fps if fps > 0 else 0.0

    cap.release()

    return {
        "fps": fps,
        "frame_count": frame_count,
        "estimated_duration_sec": duration_sec,
    }


def stats(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {
            "mean_abs_error": 0.0,
            "median_abs_error": 0.0,
            "max_abs_error": 0.0,
            "rmse": 0.0,
        }

    abs_values = np.abs(values)

    return {
        "mean_abs_error": float(abs_values.mean()),
        "median_abs_error": float(np.median(abs_values)),
        "max_abs_error": float(abs_values.max()),
        "rmse": float(np.sqrt(np.mean(values ** 2))),
    }


def affine_fit(
    source: np.ndarray,
    target: np.ndarray,
) -> dict[str, Any]:
    """
    计算 target ~= scale * source + bias。

    如果 raw PTS 是 timebase tick，这个拟合会显示出一个稳定的 scale；
    但线上实现仍应使用明确 timebase，而不是直接依赖经验拟合。
    """
    if len(source) < 2 or np.allclose(source, source[0]):
        return {
            "available": False,
            "scale": None,
            "bias": None,
            "residual": None,
        }

    matrix = np.column_stack([source, np.ones_like(source)])
    scale, bias = np.linalg.lstsq(matrix, target, rcond=None)[0]
    residual = target - (scale * source + bias)

    return {
        "available": True,
        "scale": float(scale),
        "bias": float(bias),
        "residual": stats(residual),
    }


def compare_one_video(video_path: Path) -> dict[str, Any]:
    metadata = video_metadata(video_path)
    fps = metadata["fps"]

    if fps <= 0:
        raise RuntimeError(f"无法获取有效 FPS：{video_path}")

    # -------------------------------------------------------------------------
    # A. 当前 motion-vector-extractor 路径
    # -------------------------------------------------------------------------
    mv_t0 = now_ms()
    all_frames = extract_motion_vectors(str(video_path))
    mv_extract_ms = now_ms() - mv_t0

    mv_iframes = [
        frame
        for frame in all_frames
        if str(frame.get("frame_type", "")).upper() == "I"
    ]

    mv_frame_indices = np.asarray(
        [float(frame["frame_idx"]) for frame in mv_iframes],
        dtype=np.float64,
    )
    mv_raw_pts = np.asarray(
        [float(frame["pts"]) for frame in mv_iframes],
        dtype=np.float64,
    )
    mv_frameidx_sec = mv_frame_indices / fps

    # 检查当前 pts 是否只是四元组 read() 下的 frame_idx 回退值。
    pts_is_frame_idx_fallback = bool(
        len(mv_raw_pts) == len(mv_frame_indices)
        and np.allclose(mv_raw_pts, mv_frame_indices)
    )

    # -------------------------------------------------------------------------
    # B. 当前 FFprobe 路径
    # -------------------------------------------------------------------------
    ffprobe_t0 = now_ms()
    ffprobe_pts_sec = np.asarray(
        get_video_pts_for_iframes(str(video_path)),
        dtype=np.float64,
    )
    ffprobe_ms = now_ms() - ffprobe_t0

    # -------------------------------------------------------------------------
    # C. 按 I 帧顺序比较
    # -------------------------------------------------------------------------
    count_mv = len(mv_iframes)
    count_ffprobe = len(ffprobe_pts_sec)
    matched_count = min(count_mv, count_ffprobe)

    if matched_count == 0:
        raise RuntimeError(
            "没有可比较的 I 帧："
            f"mv_iframes={count_mv}, ffprobe_iframes={count_ffprobe}"
        )

    raw_pts_matched = mv_raw_pts[:matched_count]
    frameidx_sec_matched = mv_frameidx_sec[:matched_count]
    ffprobe_sec_matched = ffprobe_pts_sec[:matched_count]

    # 1) 假设 raw pts 本身就是秒，直接比较。
    raw_direct_error = raw_pts_matched - ffprobe_sec_matched

    # 2) 假设 frame_idx / fps 是秒，比较 CFR 视频上的误差。
    frameidx_error = frameidx_sec_matched - ffprobe_sec_matched

    # 3) 若 raw pts 是 timebase tick，计算 affine 拟合质量。
    raw_pts_fit = affine_fit(
        raw_pts_matched,
        ffprobe_sec_matched,
    )

    frame_duration_sec = 1.0 / fps
    frameidx_error_frames = frameidx_error * fps

    # -------------------------------------------------------------------------
    # D. 自动给出保守结论
    # -------------------------------------------------------------------------
    direct_raw_stats = stats(raw_direct_error)
    frameidx_stats = stats(frameidx_error)
    frameidx_frame_stats = stats(frameidx_error_frames)

    count_match = count_mv == count_ffprobe

    if (
        count_match
        and not pts_is_frame_idx_fallback
        and direct_raw_stats["max_abs_error"] <= DIRECT_PTS_TOLERANCE_SEC
    ):
        verdict = (
            "SAFE_DIRECT_REUSE: MV extractor 的 raw pts 看起来已是秒级时间戳，"
            "可进一步验证后直接代替 FFprobe PTS。"
        )

    elif (
        count_match
        and frameidx_frame_stats["max_abs_error"]
        <= FRAME_INDEX_TOLERANCE_FRAMES
    ):
        verdict = (
            "CFR_FRAME_INDEX_REUSE: raw pts 当前等于 frame_idx 或可忽略；"
            "对该 CFR 视频，frame_idx / fps 与 FFprobe PTS 在约一帧误差内。"
            "可考虑以 frame_idx/fps 代替第二次 FFprobe，但需先确认数据集无 VFR 视频。"
        )

    elif (
        count_match
        and raw_pts_fit["available"]
        and raw_pts_fit["residual"]["max_abs_error"]
        <= DIRECT_PTS_TOLERANCE_SEC
    ):
        verdict = (
            "TIMEBASE_CONVERSION_POSSIBLE: raw pts 不是秒，但可以通过稳定的线性"
            "timebase 映射到 FFprobe 秒级时间。应寻找真实 stream timebase，"
            "不要在线上直接使用本脚本的拟合参数。"
        )

    else:
        verdict = (
            "NOT_SAFE_YET: 当前 MV 路径的 PTS 与 FFprobe 结果未能可靠对齐，"
            "暂不应删除 FFprobe PTS 流程。"
        )

    preview = []
    for index in range(min(PRINT_FIRST_N, matched_count)):
        preview.append(
            {
                "ordinal": index,
                "mv_frame_idx": int(mv_frame_indices[index]),
                "mv_raw_pts": float(mv_raw_pts[index]),
                "frame_idx_over_fps_sec": float(mv_frameidx_sec[index]),
                "ffprobe_pts_sec": float(ffprobe_pts_sec[index]),
                "frameidx_minus_ffprobe_ms": float(
                    (mv_frameidx_sec[index] - ffprobe_pts_sec[index]) * 1000.0
                ),
            }
        )

    return {
        "video": str(video_path),
        "metadata": metadata,
        "timing_ms": {
            "extract_motion_vectors": mv_extract_ms,
            "get_video_pts_for_iframes": ffprobe_ms,
        },
        "counts": {
            "mv_iframes": count_mv,
            "ffprobe_iframes": count_ffprobe,
            "matched_iframes": matched_count,
            "counts_exact_match": count_match,
        },
        "mv_pts_is_frameidx_fallback": pts_is_frame_idx_fallback,
        "comparison": {
            "raw_pts_as_seconds_vs_ffprobe_seconds": direct_raw_stats,
            "frameidx_over_fps_vs_ffprobe_seconds": frameidx_stats,
            "frameidx_over_fps_vs_ffprobe_frames": frameidx_frame_stats,
            "raw_pts_to_ffprobe_affine_fit": raw_pts_fit,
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
        f"FPS={metadata['fps']:.6f}, "
        f"frame_count={metadata['frame_count']:.0f}, "
        f"estimated_duration={metadata['estimated_duration_sec']:.3f}s"
    )
    log(
        f"MV extract: {timing['extract_motion_vectors'] / 1000.0:.3f}s | "
        f"FFprobe PTS: {timing['get_video_pts_for_iframes'] / 1000.0:.3f}s"
    )
    log(
        f"I 帧数量: MV={counts['mv_iframes']}, "
        f"FFprobe={counts['ffprobe_iframes']}, "
        f"matched={counts['matched_iframes']}, "
        f"exact_match={counts['counts_exact_match']}"
    )
    log(
        "MV raw pts 是否等于 frame_idx 回退值: "
        f"{result['mv_pts_is_frameidx_fallback']}"
    )

    raw_stats = comparison["raw_pts_as_seconds_vs_ffprobe_seconds"]
    frame_stats = comparison["frameidx_over_fps_vs_ffprobe_seconds"]
    frame_error_stats = comparison["frameidx_over_fps_vs_ffprobe_frames"]

    log(
        "raw_pts 直接当秒比较："
        f"MAE={raw_stats['mean_abs_error']:.6f}s, "
        f"max={raw_stats['max_abs_error']:.6f}s"
    )
    log(
        "frame_idx/fps 比较："
        f"MAE={frame_stats['mean_abs_error']:.6f}s, "
        f"max={frame_stats['max_abs_error']:.6f}s, "
        f"max_frame_error={frame_error_stats['max_abs_error']:.3f} frames"
    )

    affine = comparison["raw_pts_to_ffprobe_affine_fit"]
    if affine["available"]:
        residual = affine["residual"]
        log(
            "raw_pts → ffprobe 秒级时间拟合："
            f"sec = {affine['scale']:.12g} * raw_pts "
            f"+ {affine['bias']:.12g}, "
            f"max residual={residual['max_abs_error']:.6f}s"
        )

    log(f"结论: {result['verdict']}")
    log("前几个 I 帧：")

    for row in result["preview"]:
        log(
            f"  #{row['ordinal']:02d} | "
            f"frame_idx={row['mv_frame_idx']:6d} | "
            f"raw_pts={row['mv_raw_pts']:12.6f} | "
            f"frame_idx/fps={row['frame_idx_over_fps_sec']:10.6f}s | "
            f"ffprobe={row['ffprobe_pts_sec']:10.6f}s | "
            f"diff={row['frameidx_minus_ffprobe_ms']:9.3f}ms"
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

    log("=" * 100)
    log("MV extractor PTS reuse check")
    log("=" * 100)
    log(f"视频数量: {len(videos)}")

    results: list[dict[str, Any]] = []

    for index, video_path in enumerate(videos, start=1):
        log("\n" + "─" * 100)
        log(f"[{index}/{len(videos)}]")

        try:
            result = compare_one_video(video_path)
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