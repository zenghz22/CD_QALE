#!/usr/bin/env python3
"""
三柱冷启动读取/提取耗时图。

每个视频有三根柱：

左柱：
    Regular VLM sampling
    均匀读取 MAX_REGULAR_VLM_FRAMES 张 RGB/PIL 帧。
    对应常规 VLM 在 processor 前的读取成本。

中柱：
    Sequential one-frame-per-GOP
    顺序解码全视频一次；每个 GOP 保留一张 I 帧。
    不使用“每个 GOP 一次随机 seek”的慢速实现。

右柱（堆叠）：
    CD-QALE feature extraction
    MV extraction
    + I-frame thumbnail
    + I-frame PTS probe
    + GOP split
    + MV stats + MV field aggregation。

输出：
- cdqale_three_way_breakdown.json
- cdqale_three_way_breakdown.png
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


# =============================================================================
# 用户配置
# =============================================================================

VIDEO_ROOT = Path(
    "/home/zenghanzhang/STC/data/mlvu_zhz_sample5/mlvu_zhz_sample5"
)

NUM_SAMPLES = 5
RECURSIVE = False

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".avi",
    ".mov",
    ".webm",
    ".m4v",
}


# 左柱：常规视觉/VLM 路线的时间密度采样率。
# 1.0 表示每秒约采样 1 帧。
BASELINE_SAMPLE_FPS = 1

# 可选安全上限：
# <= 0 表示不限制，严格遵循 duration × BASELINE_SAMPLE_FPS。
# 例如设置为 300，则最长只读取 300 帧。
MAX_BASELINE_SAMPLED_FRAMES = 0

# 当前 CD-QALE 特征默认尺寸。
DC_WIDTH = 32
DC_HEIGHT = 18
MV_FIELD_H = 16
MV_FIELD_W = 9

OUTPUT_JSON = Path("cdqale_three_way_breakdown_optimized.json")
OUTPUT_PNG = Path("cdqale_three_way_breakdown_optimized.png")
PLOT_DPI = 180


# =============================================================================
# 项目导入
# =============================================================================

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from data.bitstream_parser import (
    #compute_mv_field_map,
    compute_mv_stats,
    extract_iframe_thumbnails,
    extract_motion_vectors,
    get_video_fps,
    get_iframe_pts_from_frame_indices,
    split_into_gops,
)


# =============================================================================
# 基础函数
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


def uniform_indices(total: int, count: int) -> list[int]:
    if total <= 0 or count <= 0:
        return []

    return np.linspace(
        0,
        total - 1,
        min(total, count),
        dtype=int,
    ).tolist()


def short_name(video_path: Path, max_len: int = 16) -> str:
    text = video_path.stem
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


# =============================================================================
# 候选优化：向量化 MV field 聚合
# 仅供本 profiling 脚本使用；暂不修改项目正式实现。
# =============================================================================

def compute_mv_field_map_vectorized(
    gop_frames: list[dict[str, Any]],
    field_h: int = 16,
    field_w: int = 9,
) -> np.ndarray:
    """
    与 data.bitstream_parser.compute_mv_field_map 保持相同输出语义，
    但将“每个 MV 块的 Python for-loop”替换为 NumPy 向量化聚合。

    注意：
    - 此函数是经过独立一致性验证的 profiling 候选实现；
    - 不会改动项目正式推理/训练流程；
    - 相同格子中出现同幅值并列最大 MV 时，保留最早的 MV，
      与旧版逐块扫描的更新语义一致。
    """
    max_mag_map = np.zeros((field_h, field_w), dtype=np.float32)
    dominant_dx = np.zeros((field_h, field_w), dtype=np.float32)
    dominant_dy = np.zeros((field_h, field_w), dtype=np.float32)

    n_cells = field_h * field_w
    global_max_mag = max_mag_map.reshape(-1)
    global_dx = dominant_dx.reshape(-1)
    global_dy = dominant_dy.reshape(-1)

    for frame in gop_frames:
        if frame["frame_type"] not in ("P", "B"):
            continue

        mvs = frame["mvs"]
        if len(mvs) == 0:
            continue

        motion_x = mvs[:, 2] - mvs[:, 0]
        motion_y = mvs[:, 3] - mvs[:, 1]
        magnitude = np.sqrt(motion_x ** 2 + motion_y ** 2).astype(
            np.float32,
            copy=False,
        )

        n_blocks = len(mvs)
        n_cols_est = max(1, int(np.sqrt(n_blocks * 16 / 9)))
        n_rows_est = max(1, n_blocks // n_cols_est)
        usable_blocks = min(n_blocks, n_rows_est * n_cols_est)

        if usable_blocks <= 0:
            continue

        indices = np.arange(usable_blocks)
        rows = indices // n_cols_est
        cols = indices % n_cols_est

        grid_rows = np.minimum(
            (rows * field_h / max(n_rows_est, 1)).astype(np.int64),
            field_h - 1,
        )
        grid_cols = np.minimum(
            (cols * field_w / max(n_cols_est, 1)).astype(np.int64),
            field_w - 1,
        )
        flat_cells = grid_rows * field_w + grid_cols

        frame_mag = magnitude[:usable_blocks]
        frame_dx = motion_x[:usable_blocks]
        frame_dy = motion_y[:usable_blocks]

        # 取得“当前帧内”每个 cell 的最大运动幅度。
        local_max_mag = np.zeros(n_cells, dtype=np.float32)
        np.maximum.at(local_max_mag, flat_cells, frame_mag)

        # 仅考虑每个 cell 内达到最大幅度的 MV。
        candidate_mask = frame_mag == local_max_mag[flat_cells]
        candidate_indices = np.flatnonzero(candidate_mask)

        if len(candidate_indices) == 0:
            continue

        candidate_cells = flat_cells[candidate_indices]

        # np.unique + return_index 保证并列最大值时使用最早出现的块。
        unique_cells, first_positions = np.unique(
            candidate_cells,
            return_index=True,
        )
        best_indices = candidate_indices[first_positions]
        best_mag = frame_mag[best_indices]

        # 只有严格更大时覆盖：与旧版 if magnitude[idx] > max_mag 一致。
        update_mask = best_mag > global_max_mag[unique_cells]
        update_cells = unique_cells[update_mask]
        update_indices = best_indices[update_mask]

        global_max_mag[update_cells] = frame_mag[update_indices]
        global_dx[update_cells] = frame_dx[update_indices]
        global_dy[update_cells] = frame_dy[update_indices]

    max_val = max(float(max_mag_map.max()), 1e-8)

    return np.stack(
        [
            dominant_dx / max_val,
            dominant_dy / max_val,
        ],
        axis=0,
    ).astype(np.float32)


# =============================================================================
# 左柱：常规 VLM 的有限帧读取
# =============================================================================

def regular_vlm_uniform_sampling(
    video_path: Path,
    sample_fps: float,
    max_sampled_frames: int = 0,
) -> dict[str, Any]:
    """
    模拟常规视觉/VLM 在 processor 前的时间密度采样：

        视频时长 × sample_fps
        → 得到目标采样帧数
        → 在全视频范围内均匀读取 RGB/PIL 帧

    例如：
        sample_fps = 1.0
        740 秒视频 → 约读取 740 帧。

    注意：
    - 本函数只测 RGB/PIL 读取，不调用 VLM processor 或模型。
    - max_sampled_frames <= 0 表示不截断。
    """
    if sample_fps <= 0:
        raise ValueError(
            f"sample_fps must be positive, got {sample_fps}"
        )

    t0 = now_ms()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV 无法打开视频：{video_path}")

    video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    if video_fps <= 0 or frame_count <= 0:
        cap.release()
        raise RuntimeError(
            f"无法读取视频 FPS 或帧数：{video_path}"
        )

    duration_sec = frame_count / video_fps

    # 与视频时长成正比的目标帧数。
    requested_frames = max(
        1,
        int(round(duration_sec * sample_fps)),
    )

    # 可选上限；默认 0，不截断。
    if max_sampled_frames > 0:
        requested_frames = min(
            requested_frames,
            max_sampled_frames,
        )

    sample_indices = uniform_indices(
        frame_count,
        requested_frames,
    )

    frames: list[Image.Image] = []
    failed_reads = 0

    for frame_index in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame_bgr = cap.read()

        if not ok:
            failed_reads += 1
            continue

        frame_rgb = cv2.cvtColor(
            frame_bgr,
            cv2.COLOR_BGR2RGB,
        )
        frames.append(Image.fromarray(frame_rgb))

    cap.release()

    return {
        "total_ms": now_ms() - t0,
        "video_fps": video_fps,
        "video_frame_count": frame_count,
        "duration_sec": duration_sec,
        "sample_fps": sample_fps,
        "requested_frames": requested_frames,
        "read_frames": len(frames),
        "failed_reads": failed_reads,
    }


# =============================================================================
# 中柱：顺序完整 decode，每个 GOP 保留一帧
# =============================================================================

def get_iframe_indices(video_path: Path) -> tuple[list[int], float]:
    """
    用 ffprobe 找到完整帧序列中所有 I 帧的位置。
    """
    t0 = now_ms()

    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_frames",
        "-show_entries", "frame=pict_type",
        "-of", "json",
        str(video_path),
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True,
    )

    frame_info = json.loads(result.stdout).get("frames", [])

    iframe_indices = [
        index
        for index, frame in enumerate(frame_info)
        if frame.get("pict_type") == "I"
    ]

    return iframe_indices, now_ms() - t0


def sequential_one_frame_per_gop(
    video_path: Path,
) -> dict[str, Any]:
    """
    顺序读取全视频一次，而不是对每个 GOP 重复随机 seek。

    遇到 I 帧时，保留一张 RGB/PIL 图像。
    """
    iframe_indices, probe_ms = get_iframe_indices(video_path)
    iframe_set = set(iframe_indices)

    t0 = now_ms()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV 无法打开视频：{video_path}")

    frame_index = 0
    kept_frames: list[Image.Image] = []

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break

        if frame_index in iframe_set:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            kept_frames.append(Image.fromarray(frame_rgb))

        frame_index += 1

    cap.release()

    decode_ms = now_ms() - t0

    return {
        "total_ms": probe_ms + decode_ms,
        "iframe_probe_ms": probe_ms,
        "sequential_decode_to_pil_ms": decode_ms,
        "n_gops_probe": len(iframe_indices),
        "n_iframes_kept": len(kept_frames),
        "n_total_frames_decoded": frame_index,
    }


# =============================================================================
# 右柱：CD-QALE 特征提取 breakdown
# =============================================================================

def cdqale_feature_extraction_breakdown(
    video_path: Path,
) -> dict[str, Any]:
    """
    等价复现 extract_video_features()，仅增加逐步骤计时。
    """
    timings: dict[str, float] = {}

    t0 = now_ms()
    all_frames = extract_motion_vectors(str(video_path))
    timings["mv_extraction_ms"] = now_ms() - t0

    t0 = now_ms()
    iframe_thumbnails = extract_iframe_thumbnails(
        str(video_path),
        out_width=DC_WIDTH,
        out_height=DC_HEIGHT,
    )
    timings["iframe_thumbnail_ms"] = now_ms() - t0

    t0 = now_ms()
    fps = get_video_fps(str(video_path))
    iframe_pts = get_iframe_pts_from_frame_indices(
        all_frames,
        fps,
    )
    timings["iframe_timestamp_from_frameidx_ms"] = now_ms() - t0

    t0 = now_ms()
    gops = split_into_gops(all_frames)
    timings["gop_split_ms"] = now_ms() - t0

    t0 = now_ms()

    for gop in gops:
        gop_idx = int(gop["gop_idx"])

        if gop_idx < len(iframe_thumbnails):
            _dc_thumbnail = iframe_thumbnails[gop_idx]["thumbnail"]
        else:
            _dc_thumbnail = np.zeros(
                (3, DC_HEIGHT, DC_WIDTH),
                dtype=np.float32,
            )

        _mv_stats = compute_mv_stats(gop["frames"])
        _mv_field = compute_mv_field_map_vectorized(
            gop["frames"],
            field_h=MV_FIELD_H,
            field_w=MV_FIELD_W,
        )

    timings["gop_feature_aggregation_ms"] = now_ms() - t0

    return {
        "implementation": "vectorized_candidate",
        "mv_field_implementation": "numpy_vectorized",  
        "total_ms": float(sum(timings.values())),
        "timings_ms": timings,
        "n_mv_frames": len(all_frames),
        "n_iframe_thumbnails": len(iframe_thumbnails),
        "n_iframe_pts": len(iframe_pts),
        "n_gops": len(gops),
    }


# =============================================================================
# 绘图
# =============================================================================

def horizontal_total_label(
    x: float,
    y: float,
    text: str,
) -> None:
    """
    柱顶总时间标签：rotation=0，因此文字始终横排。
    """
    plt.text(
        x,
        y,
        text,
        ha="center",
        va="bottom",
        fontsize=8,
        rotation=0,
    )


def plot_three_way(records: list[dict[str, Any]]) -> None:
    valid = [
        record
        for record in records
        if record.get("status") == "ok"
    ]

    if not valid:
        log("没有成功样本，无法生成绘图。")
        return

    x = np.arange(len(valid))
    width = 0.24

    regular_values = np.array(
        [
            float(record["regular_vlm_read"]["total_ms"]) / 1000.0
            for record in valid
        ]
    )

    sequential_values = np.array(
        [
            float(record["sequential_gop_read"]["total_ms"]) / 1000.0
            for record in valid
        ]
    )

    cdqale_specs = [
        ("mv_extraction_ms", "MV extraction", "#E45756"),
        ("iframe_thumbnail_ms", "I-frame thumbnail", "#F58518"),
        (
            "iframe_timestamp_from_frameidx_ms",
            "I-frame timestamp from frame_idx / FPS",
            "#54A24B",
        ),
        ("gop_split_ms", "GOP split", "#4C78A8"),
        (
            "gop_feature_aggregation_ms",
            "MV stats + vectorized MV field",
            "#B279A2",
        ),
    ]

    plt.figure(figsize=(max(12, len(valid) * 2.5), 7))

    # 左柱：常规 VLM 读取有限帧。
    plt.bar(
        x - width,
        regular_values,
        width=width,
        color="#72B7B2",
        label=(
            f"Regular temporal sampling "
            f"({BASELINE_SAMPLE_FPS:g} frame/s, RGB before processor)"
        ),
    )

    # 中柱：顺序完整解码，每 GOP 一帧。
    plt.bar(
        x,
        sequential_values,
        width=width,
        color="#9D755D",
        label="Sequential decode (one I-frame per GOP)",
    )

    # 右柱：CD-QALE 堆叠柱。
    bottoms = np.zeros(len(valid), dtype=np.float64)

    for key, label, color in cdqale_specs:
        values = np.array(
            [
                float(
                    record["cdqale_feature_extract"]["timings_ms"][key]
                ) / 1000.0
                for record in valid
            ]
        )

        plt.bar(
            x + width,
            values,
            width=width,
            bottom=bottoms,
            color=color,
            label=label,
        )

        bottoms += values

    # 三类柱顶总时间，全部横排。
    for index, value in enumerate(regular_values):
        horizontal_total_label(
            x[index] - width,
            value,
            f"{value:.2f}s",
        )

    for index, value in enumerate(sequential_values):
        horizontal_total_label(
            x[index],
            value,
            f"{value:.2f}s",
        )

    for index, value in enumerate(bottoms):
        horizontal_total_label(
            x[index] + width,
            value,
            f"{value:.2f}s",
        )

    # 横坐标：序号、视频名、左柱实际采样帧数。
    x_labels = []

    for index, record in enumerate(valid, start=1):
        video_name = short_name(Path(record["video"]))
        sampled_frames = record["regular_vlm_read"]["read_frames"]

        x_labels.append(
            f"{index}\n{video_name}\nsample={sampled_frames}"
        )

    plt.xticks(x, x_labels)
    plt.xlabel("Video index / name / regular-VLM sampled frames")
    plt.ylabel("Time (seconds)")
    plt.title(
        "Cold-start cost: regular VLM sampling vs sequential GOP read "
        "vs CD-QALE (vectorized MV-field candidate)"
    )
    plt.grid(axis="y", linestyle="--", alpha=0.35)

    plt.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        borderaxespad=0.0,
    )

    plt.tight_layout()
    plt.savefig(
        OUTPUT_PNG,
        dpi=PLOT_DPI,
        bbox_inches="tight",
    )
    plt.close()

    log(f"柱状图已保存：{OUTPUT_PNG}")


# =============================================================================
# 主程序
# =============================================================================

def main() -> None:
    videos = list_videos(VIDEO_ROOT)

    if NUM_SAMPLES > 0:
        videos = videos[:NUM_SAMPLES]

    if not videos:
        raise RuntimeError(f"未找到视频：{VIDEO_ROOT}")

    log("=" * 100)
    log("Three-way CD-QALE cold-start profiling")
    log("=" * 100)
    log(f"VIDEO_ROOT: {VIDEO_ROOT}")
    log(f"视频数量: {len(videos)}")
    log(
        "常规 baseline 时间密度采样率："
        f"{BASELINE_SAMPLE_FPS:.3f} 帧/秒"
    )

    if MAX_BASELINE_SAMPLED_FRAMES > 0:
        log(
            "常规 baseline 最大采样帧数："
            f"{MAX_BASELINE_SAMPLED_FRAMES}"
        )
    else:
        log("常规 baseline 采样帧数：不设上限")

    records: list[dict[str, Any]] = []

    for index, video_path in enumerate(videos, start=1):
        log("\n" + "─" * 100)
        log(f"[{index}/{len(videos)}] {video_path.name}")

        record: dict[str, Any] = {
            "index": index,
            "video": str(video_path),
            "status": "ok",
        }

        try:
            regular_read = regular_vlm_uniform_sampling(
            video_path,
            sample_fps=BASELINE_SAMPLE_FPS,
            max_sampled_frames=MAX_BASELINE_SAMPLED_FRAMES,
        )

            sequential_read = sequential_one_frame_per_gop(
                video_path,
            )

            cdqale_extract = cdqale_feature_extraction_breakdown(
                video_path,
            )

            record["regular_vlm_read"] = regular_read
            record["sequential_gop_read"] = sequential_read
            record["cdqale_feature_extract"] = cdqale_extract

            timing = cdqale_extract["timings_ms"]
            
            log(
                "    MV field implementation："
                f"{cdqale_extract['mv_field_implementation']}"
            )
            log("  [左柱] Regular temporal sampling before VLM processor")
            log(
                f"    视频时长：{regular_read['duration_sec']:.3f} s | "
                f"视频 FPS：{regular_read['video_fps']:.3f}"
            )
            log(
                f"    采样率：{regular_read['sample_fps']:.3f} 帧/秒 | "
                f"RGB 帧：{regular_read['read_frames']}/"
                f"{regular_read['requested_frames']}"
            )
            log(f"    总读取时间：{regular_read['total_ms']:.1f} ms")

            log("  [中柱] Sequential one-frame-per-GOP")
            log(f"    GOP/I 帧数：{sequential_read['n_gops_probe']}")
            log(
                f"    I-frame probe："
                f"{sequential_read['iframe_probe_ms']:.1f} ms"
            )
            log(
                f"    顺序完整解码："
                f"{sequential_read['sequential_decode_to_pil_ms']:.1f} ms"
            )
            log(f"    总时间：{sequential_read['total_ms']:.1f} ms")

            log(
                "  [右柱] CD-QALE feature extraction "
                "(vectorized MV-field candidate)"
            )
            log(f"    MV extraction：{timing['mv_extraction_ms']:.1f} ms")
            log(
                f"    I-frame thumbnail："
                f"{timing['iframe_thumbnail_ms']:.1f} ms"
            )
            log(
                f"    I-frame PTS probe："
                f"{timing['iframe_timestamp_from_frameidx_ms']:.1f} ms"
            )
            log(f"    GOP split：{timing['gop_split_ms']:.1f} ms")
            log(
                f"    MV stats + vectorized MV field："
                f"{timing['gop_feature_aggregation_ms']:.1f} ms"
            )
            log(f"    总时间：{cdqale_extract['total_ms']:.1f} ms")

        except Exception as exc:
            record["status"] = "error"
            record["error"] = f"{type(exc).__name__}: {exc}"
            log(f"  ERROR: {record['error']}")

        records.append(record)

        OUTPUT_JSON.write_text(
            json.dumps(records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    plot_three_way(records)

    valid = [
        record
        for record in records
        if record.get("status") == "ok"
    ]

    if valid:
        regular_mean = np.mean(
            [
                record["regular_vlm_read"]["total_ms"]
                for record in valid
            ]
        )
        sequential_mean = np.mean(
            [
                record["sequential_gop_read"]["total_ms"]
                for record in valid
            ]
        )
        cdqale_mean = np.mean(
            [
                record["cdqale_feature_extract"]["total_ms"]
                for record in valid
            ]
        )

        log("\n" + "=" * 100)
        log("[汇总]")
        log(f"左柱常规 VLM 读取平均：{regular_mean / 1000.0:.3f} s")
        log(f"中柱逐 GOP 顺序读取平均：{sequential_mean / 1000.0:.3f} s")
        log(f"右柱 CD-QALE 特征提取平均：{cdqale_mean / 1000.0:.3f} s")
        log(f"JSON：{OUTPUT_JSON}")
        log(f"PNG：{OUTPUT_PNG}")


if __name__ == "__main__":
    main()