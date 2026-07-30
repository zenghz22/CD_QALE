#!/usr/bin/env python3
"""
验证 compute_mv_field_map_vectorized() 是否与当前
data.bitstream_parser.compute_mv_field_map() 等价，并测量加速比。

本脚本不会修改项目代码。

运行顺序建议：
1. MAX_GOPS_PER_VIDEO = 10，先验证正确性；
2. MAX_GOPS_PER_VIDEO = 0，验证整段视频所有 GOP；
3. 若 max_abs_error == 0 且 mismatch_elements == 0，
   再考虑把新函数写入 data/bitstream_parser.py。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


# =============================================================================
# 用户配置
# =============================================================================

VIDEO_ROOT = Path(
    "/home/zenghanzhang/STC/data/mlvu_zhz_sample5/mlvu_zhz_sample5"
)

# 建议先从问题最明显的最长视频开始。
SINGLE_VIDEO=None

# SINGLE_VIDEO=None 时才生效。
NUM_VIDEOS = 5
RECURSIVE = False

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".avi",
    ".mov",
    ".webm",
    ".m4v",
}

# 0 表示验证视频中全部 GOP。
# 建议先设为 10，确认正确后再改为 0。
MAX_GOPS_PER_VIDEO = 0

FIELD_H = 16
FIELD_W = 9

# 验证容差。
# 理论上新旧结果应完全一致，因此设得非常严格。
ATOL = 1e-7
RTOL = 1e-7

OUTPUT_JSON = Path("mv_field_vectorization_validation.json")


# =============================================================================
# 导入项目现有函数
# =============================================================================

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from data.bitstream_parser import (  # noqa: E402
    compute_mv_field_map,
    extract_motion_vectors,
    split_into_gops,
)


# =============================================================================
# 基础工具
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


def select_gop_indices(total_gops: int, max_gops: int) -> list[int]:
    """
    max_gops <= 0：全部 GOP。
    max_gops > 0：在整个视频范围内均匀选择若干 GOP。
    """
    if total_gops <= 0:
        return []

    if max_gops <= 0 or max_gops >= total_gops:
        return list(range(total_gops))

    return np.linspace(
        0,
        total_gops - 1,
        max_gops,
        dtype=int,
    ).tolist()


def count_mv_blocks(gop_frames: list[dict[str, Any]]) -> int:
    """
    统计该 GOP 内所有 P/B 帧中参与 MV field 计算的 MV block 数。
    """
    total = 0

    for frame in gop_frames:
        if frame["frame_type"] not in ("P", "B"):
            continue

        mvs = frame["mvs"]
        total += len(mvs)

    return total


# =============================================================================
# 新实现：向量化 MV field map
# =============================================================================

def compute_mv_field_map_vectorized(
    gop_frames: list[dict[str, Any]],
    field_h: int = 16,
    field_w: int = 9,
) -> np.ndarray:
    """
    当前 compute_mv_field_map() 的向量化候选实现。

    目标：
    - 保持旧实现语义；
    - 每个格子保留全 GOP 内最大运动幅度对应的 dx/dy；
    - 使用严格 > 更新规则，尽量保持相同 tie-breaking；
    - 移除“每个 MV block 一次 Python for-loop”。

    输出：
        (2, field_h, field_w), float32
    """
    n_cells = field_h * field_w

    # 与旧实现一致：初始 max magnitude 全为零。
    global_max_mag = np.zeros(n_cells, dtype=np.float32)
    global_dx = np.zeros(n_cells, dtype=np.float32)
    global_dy = np.zeros(n_cells, dtype=np.float32)

    for frame in gop_frames:
        if frame["frame_type"] not in ("P", "B"):
            continue

        mvs = frame["mvs"]
        if len(mvs) == 0:
            continue

        motion_x = mvs[:, 2] - mvs[:, 0]
        motion_y = mvs[:, 3] - mvs[:, 1]
        magnitude = np.sqrt(motion_x**2 + motion_y**2)

        n_blocks = len(mvs)

        # 必须与旧实现使用完全相同的 block 网格估计方式。
        n_cols_est = max(1, int(np.sqrt(n_blocks * 16 / 9)))
        n_rows_est = max(1, n_blocks // n_cols_est)
        n_used = min(n_blocks, n_rows_est * n_cols_est)

        if n_used <= 0:
            continue

        indices = np.arange(n_used, dtype=np.int64)

        rows = indices // n_cols_est
        cols = indices % n_cols_est

        grid_rows = rows * field_h // n_rows_est
        grid_cols = cols * field_w // n_cols_est

        grid_rows = np.minimum(grid_rows, field_h - 1)
        grid_cols = np.minimum(grid_cols, field_w - 1)

        flat_cells = grid_rows * field_w + grid_cols

        frame_mag = magnitude[:n_used]
        frame_dx = motion_x[:n_used]
        frame_dy = motion_y[:n_used]

        # 对本帧每个格子求最大 MV magnitude。
        # np.maximum.at 是散点式归约，避免 Python block 循环。
        local_max_mag = np.zeros(n_cells, dtype=np.float32)
        np.maximum.at(local_max_mag, flat_cells, frame_mag)

        # 找到每个格子中“第一个达到最大值”的 block。
        # 旧实现使用严格 >，所以同一帧内部若出现 magnitude tie，
        # 会保留最先遍历到的 block；这里保持这一行为。
        candidate_mask = frame_mag == local_max_mag[flat_cells]
        candidate_indices = np.flatnonzero(candidate_mask)

        if candidate_indices.size == 0:
            continue

        candidate_cells = flat_cells[candidate_indices]

        # np.unique(..., return_index=True) 对每个 cell 给出其第一次出现，
        # 即原 block 顺序中最先达到最大 magnitude 的位置。
        unique_cells, first_positions = np.unique(
            candidate_cells,
            return_index=True,
        )

        best_indices = candidate_indices[first_positions]
        best_mag = frame_mag[best_indices]
        best_dx = frame_dx[best_indices]
        best_dy = frame_dy[best_indices]

        # 与旧逻辑一致：只在严格更大时更新。
        update_mask = best_mag > global_max_mag[unique_cells]

        if np.any(update_mask):
            cells_to_update = unique_cells[update_mask]

            global_max_mag[cells_to_update] = best_mag[update_mask]
            global_dx[cells_to_update] = best_dx[update_mask]
            global_dy[cells_to_update] = best_dy[update_mask]

    max_val = max(float(global_max_mag.max()), 1e-8)

    result = np.stack(
        [
            global_dx.reshape(field_h, field_w) / max_val,
            global_dy.reshape(field_h, field_w) / max_val,
        ],
        axis=0,
    )

    return result.astype(np.float32)


# =============================================================================
# 验证逻辑
# =============================================================================

def validate_one_gop(
    gop: dict[str, Any],
) -> dict[str, Any]:
    gop_frames = gop["frames"]

    t0 = now_ms()
    old_field = compute_mv_field_map(
        gop_frames,
        field_h=FIELD_H,
        field_w=FIELD_W,
    )
    old_ms = now_ms() - t0

    t0 = now_ms()
    new_field = compute_mv_field_map_vectorized(
        gop_frames,
        field_h=FIELD_H,
        field_w=FIELD_W,
    )
    new_ms = now_ms() - t0

    diff = np.abs(old_field - new_field)

    exact_equal = bool(np.array_equal(old_field, new_field))
    allclose = bool(
        np.allclose(
            old_field,
            new_field,
            atol=ATOL,
            rtol=RTOL,
        )
    )

    mismatch_mask = diff > ATOL

    return {
        "gop_idx": int(gop["gop_idx"]),
        "n_frames_in_gop": len(gop_frames),
        "n_mv_blocks": count_mv_blocks(gop_frames),
        "old_ms": old_ms,
        "new_ms": new_ms,
        "speedup": old_ms / new_ms if new_ms > 0 else None,
        "exact_equal": exact_equal,
        "allclose": allclose,
        "max_abs_error": float(diff.max()),
        "mean_abs_error": float(diff.mean()),
        "mismatch_elements": int(mismatch_mask.sum()),
        "old_field": old_field.tolist() if not allclose else None,
        "new_field": new_field.tolist() if not allclose else None,
    }


def validate_one_video(video_path: Path) -> dict[str, Any]:
    log(f"读取 MV：{video_path.name}")

    t0 = now_ms()
    all_frames = extract_motion_vectors(str(video_path))
    mv_extract_ms = now_ms() - t0

    t0 = now_ms()
    gops = split_into_gops(all_frames)
    gop_split_ms = now_ms() - t0

    selected_indices = select_gop_indices(
        len(gops),
        MAX_GOPS_PER_VIDEO,
    )

    gop_results: list[dict[str, Any]] = []

    for ordinal, gop_index in enumerate(selected_indices, start=1):
        gop = gops[gop_index]
        result = validate_one_gop(gop)
        gop_results.append(result)

        status = "PASS" if result["allclose"] else "FAIL"

        log(
            f"  [{ordinal:03d}/{len(selected_indices):03d}] "
            f"GOP={result['gop_idx']:4d} | "
            f"MV blocks={result['n_mv_blocks']:8d} | "
            f"old={result['old_ms']:9.2f}ms | "
            f"new={result['new_ms']:9.2f}ms | "
            f"speedup={result['speedup']:7.2f}x | "
            f"max_err={result['max_abs_error']:.3e} | "
            f"{status}"
        )

    old_total_ms = float(sum(row["old_ms"] for row in gop_results))
    new_total_ms = float(sum(row["new_ms"] for row in gop_results))
    total_mv_blocks = int(sum(row["n_mv_blocks"] for row in gop_results))

    passed = all(row["allclose"] for row in gop_results)

    worst = max(
        gop_results,
        key=lambda row: row["max_abs_error"],
        default=None,
    )

    return {
        "video": str(video_path),
        "status": "pass" if passed else "fail",
        "mv_extract_ms": mv_extract_ms,
        "gop_split_ms": gop_split_ms,
        "n_mv_frames": len(all_frames),
        "n_total_gops": len(gops),
        "n_validated_gops": len(gop_results),
        "selected_gop_indices": selected_indices,
        "total_mv_blocks_validated": total_mv_blocks,
        "old_total_ms": old_total_ms,
        "new_total_ms": new_total_ms,
        "total_speedup": (
            old_total_ms / new_total_ms
            if new_total_ms > 0
            else None
        ),
        "old_ms_per_mv_block": (
            old_total_ms / total_mv_blocks
            if total_mv_blocks > 0
            else None
        ),
        "new_ms_per_mv_block": (
            new_total_ms / total_mv_blocks
            if total_mv_blocks > 0
            else None
        ),
        "worst_gop": worst,
        "gop_results": gop_results,
    }


def print_video_summary(result: dict[str, Any]) -> None:
    log("\n" + "=" * 100)
    log(f"视频：{result['video']}")
    log(f"验证结论：{result['status'].upper()}")
    log(
        f"MV 帧数：{result['n_mv_frames']} | "
        f"总 GOP：{result['n_total_gops']} | "
        f"已验证 GOP：{result['n_validated_gops']}"
    )
    log(
        f"验证 MV block 总数："
        f"{result['total_mv_blocks_validated']}"
    )
    log(
        f"旧函数总时间：{result['old_total_ms'] / 1000.0:.3f}s | "
        f"新函数总时间：{result['new_total_ms'] / 1000.0:.3f}s | "
        f"加速比：{result['total_speedup']:.2f}x"
    )
    log(
        f"旧函数每 MV block："
        f"{result['old_ms_per_mv_block']:.6f} ms | "
        f"新函数每 MV block："
        f"{result['new_ms_per_mv_block']:.6f} ms"
    )

    worst = result["worst_gop"]
    if worst is not None:
        log(
            f"最大误差 GOP={worst['gop_idx']} | "
            f"max_abs_error={worst['max_abs_error']:.3e} | "
            f"mismatch_elements={worst['mismatch_elements']}"
        )


def main() -> None:
    if SINGLE_VIDEO is not None:
        videos = [SINGLE_VIDEO]
    else:
        videos = list_videos(VIDEO_ROOT)
        if NUM_VIDEOS > 0:
            videos = videos[:NUM_VIDEOS]

    if not videos:
        raise RuntimeError("没有待验证视频")

    log("=" * 100)
    log("Vectorized MV field validation")
    log("=" * 100)
    log(f"视频数量：{len(videos)}")
    log(
        "每视频验证 GOP 数："
        f"{'全部' if MAX_GOPS_PER_VIDEO <= 0 else MAX_GOPS_PER_VIDEO}"
    )

    results: list[dict[str, Any]] = []

    for index, video_path in enumerate(videos, start=1):
        log("\n" + "─" * 100)
        log(f"[{index}/{len(videos)}]")

        try:
            result = validate_one_video(video_path)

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

        if result.get("status") in ("pass", "fail"):
            print_video_summary(result)

    passed = [
        row
        for row in results
        if row.get("status") == "pass"
    ]
    failed = [
        row
        for row in results
        if row.get("status") == "fail"
    ]

    log("\n" + "=" * 100)
    log("[总结果]")
    log(f"PASS 视频数：{len(passed)}")
    log(f"FAIL 视频数：{len(failed)}")
    log(f"JSON：{OUTPUT_JSON}")

    if failed:
        log(
            "存在误差：暂时不要修改 data/bitstream_parser.py；"
            "请先检查失败 GOP 的 old_field/new_field。"
        )
    else:
        log(
            "全部验证通过：可进入下一步，使用该实现绘制新的 breakdown，"
            "并在确认性能收益后再修改项目代码。"
        )


if __name__ == "__main__":
    main()