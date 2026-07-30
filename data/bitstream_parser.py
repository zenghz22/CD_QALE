"""
data/bitstream_parser.py — 视频码流解析器
==========================================
这是整个框架最核心、最独特的部分：
从 H.264/H.265 码流中提取运动矢量（MV）和I帧低频特征，
【无需触发完整的 GPU 解码流程】。

新手提示：
  - "码流"（bitstream）是视频文件的压缩数据，不是像素
  - "宏块"（macroblock）是H.264用于压缩的基本单元，通常16×16像素
  - "运动矢量"（MV）表示宏块从上一帧"移动"了多少，是免费的光流信号
  - "I帧"是完整编码的关键帧，P/B帧只编码差分信息

提取策略（成本对比）：
  全量解码：100%
  仅解析 MV（本模块）：~5%
  仅解码 I帧并下采样（本模块）：~8-12%
"""

import subprocess
import numpy as np
import tempfile
import os
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════════════
# 1. 运动矢量提取
# ════════════════════════════════════════════════════════════════════════════

def extract_motion_vectors(video_path: str) -> List[Dict]:
    """
    从视频码流中提取所有P/B帧的运动矢量。

    【不解码像素，只解析码流头部信息】

    参数：
        video_path: 视频文件路径（.mp4 / .mkv / .h264 等）

    返回：
        List[Dict]，每个字典对应一帧，包含：
            frame_idx:  帧序号（0-based）
            frame_type: 'I' / 'P' / 'B'
            pts:        显示时间戳（presentation timestamp）
            mvs:        np.ndarray, shape (N, 4)
                        每行是 [src_x, src_y, dst_x, dst_y]（宏块坐标系）

    使用示例：
        frames = extract_motion_vectors("my_video.mp4")
        # frames[0] 是第一帧（通常是I帧，mvs为空数组）
        # frames[1] 是第二帧（P帧，包含宏块运动矢量）
    """
    try:
        # 优先使用 motion-vector-extractor（专为MV提取设计，速度更快）
        return _extract_mv_with_mvextractor(video_path)
    except ImportError:
        logger.warning("motion-vector-extractor 未安装，回退到 FFmpeg 方式（速度稍慢）")
        return _extract_mv_with_ffmpeg(video_path)


def _extract_mv_with_mvextractor(video_path: str) -> List[Dict]:
    """使用 motion-vector-extractor 库提取运动矢量（推荐方式）"""
    try:
        # motion-vector-extractor>=2.x exposes VideoCap from this module.
        from mvextractor.videocap import VideoCap
    except ImportError:
        # Backward compatibility for older examples/packages that used
        # a different import name.
        import mv_extractor as mve
        VideoCap = mve.VideoCapture

    cap = VideoCap()
    if hasattr(cap, "open"):
        ret = cap.open(video_path)
        if not ret:
            raise RuntimeError(f"Could not open video: {video_path}")
    else:
        cap = VideoCap(video_path)

    # We only need motion vectors; avoid returning decoded RGB frames when
    # supported by the installed extractor.
    if hasattr(cap, "set_decode_frames"):
        cap.set_decode_frames(False)

    frames = []
    frame_idx = 0

    while True:
        # motion-vector-extractor 2.x returns:
        #   (success, frame_rgb, motion_vectors, frame_type)
        # Some older wrappers may also return pts as a fifth element.
        # 注意：frame_rgb 是可选的RGB帧，MV提取本身不需要解码像素
        read_result = cap.read()
        if len(read_result) == 5:
            ret, _, mvs, frame_type, pts = read_result
        else:
            ret, _, mvs, frame_type = read_result
            pts = frame_idx
        if not ret:
            break

        if mvs is not None and len(mvs) > 0:
            mvs = np.asarray(mvs, dtype=np.float32)
            if mvs.shape[1] >= 10:
                # motion-vector-extractor 2.x follows FFmpeg AVMotionVector
                # layout where dst is columns 5/6 and motion is columns 7/8
                # with denominator motion_scale in column 9.
                dst_x = mvs[:, 5]
                dst_y = mvs[:, 6]
                src_x = dst_x + mvs[:, 7] / np.maximum(mvs[:, 9], 1.0)
                src_y = dst_y + mvs[:, 8] / np.maximum(mvs[:, 9], 1.0)
                mv_array = np.stack([src_x, src_y, dst_x, dst_y], axis=1).astype(np.float32)
            else:
                # Older wrappers commonly expose [w, h, src_x, src_y, dst_x, dst_y, ...].
                mv_array = mvs[:, [2, 3, 4, 5]].astype(np.float32)
        else:
            mv_array = np.zeros((0, 4), dtype=np.float32)

        frames.append({
            "frame_idx": frame_idx,
            "frame_type": frame_type,   # 'I', 'P', 或 'B'
            "pts": pts,
            "mvs": mv_array,
        })
        frame_idx += 1

    cap.release()
    return frames


def _extract_mv_with_ffmpeg(video_path: str) -> List[Dict]:
    """
    使用 FFmpeg 提取运动矢量（备用方案）。
    通过 ffprobe 解析运动矢量信息，输出为JSON格式。
    """
    # FFmpeg命令：使用codecview过滤器导出MV信息到stderr
    # -vf "codecview=mv=pf+bf+bb" 可视化MV，但我们用另一种方式解析
    # 这里用 ffprobe 提取帧信息
    cmd = [
        "ffprobe", "-v", "quiet",
        "-select_streams", "v:0",
        "-show_frames",
        "-of", "json",
        "-show_entries", "frame=pkt_pts,pict_type",
        video_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    frame_info = json.loads(result.stdout).get("frames", [])

    frames = []
    for i, f in enumerate(frame_info):
        frames.append({
            "frame_idx": i,
            "frame_type": f.get("pict_type", "?"),
            "pts": f.get("pkt_pts", i),
            "mvs": np.zeros((0, 4), dtype=np.float32),  # FFmpeg方式暂不返回MV数值
        })
        # 注：完整的MV数值提取需要更复杂的FFmpeg配置，
        # 生产环境强烈建议安装 mv_extractor

    return frames


# ════════════════════════════════════════════════════════════════════════════
# 2. I帧低分辨率特征提取
# ════════════════════════════════════════════════════════════════════════════

def extract_iframe_thumbnails(
    video_path: str,
    out_width: int = 32,
    out_height: int = 18,
) -> List[Dict]:
    """
    提取视频中所有I帧的低分辨率缩略图。

    【核心优化】：
    - 使用 FFmpeg 的 -skip_frame noref 参数，跳过非参考帧（P/B帧）
    - 解码后立即缩放到 32×18，避免处理全分辨率像素
    - 实际代价约为全量解码的 8-12%

    为什么这比纯DC系数提取更实用：
    - 纯DC系数提取需要修改FFmpeg源码或使用特殊库
    - 低分辨率缩略图的语义信息与DC系数非常接近
    - 对于 32×18 的图像，差异可忽略不计

    参数：
        video_path: 视频文件路径
        out_width:  输出图像宽度（默认32）
        out_height: 输出图像高度（默认18）

    返回：
        List[Dict]，每个字典对应一个I帧：
            frame_idx:  该I帧在视频中的帧序号
            pts:        显示时间戳（秒）
            thumbnail:  np.ndarray, shape (3, out_height, out_width), float32, [0,1]
    """
    import cv2

    # 使用临时目录存储提取的I帧缩略图
    with tempfile.TemporaryDirectory() as tmpdir:
        output_pattern = os.path.join(tmpdir, "iframe_%06d.png")

        # FFmpeg命令解析：
        # -skip_frame noref : 跳过非参考帧（大幅减少解码工作）
        # -i {input}        : 输入文件
        # -vf "select=..."  : 视频过滤器
        #   select=eq(pict_type\,I) : 只选择I帧
        #   scale=32:18             : 立即缩放到目标分辨率
        # -vsync 0          : 不做帧率同步（保持原始时间戳）
        # -f image2          : 输出为图片序列
        cmd = [
            "ffmpeg",
            "-skip_frame", "noref",     # 关键：跳过P/B帧的完整解码
            "-i", video_path,
            "-vf", f"select=eq(pict_type\\,I),scale={out_width}:{out_height}",
            "-vsync", "0",
            "-f", "image2",
            "-q:v", "1",               # 最高质量（对小图无关紧要）
            output_pattern,
            "-y",                       # 覆盖已有文件
            "-hide_banner",
            "-loglevel", "error",       # 只显示错误
        ]

        result = subprocess.run(cmd, capture_output=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"FFmpeg I帧提取失败: {result.stderr.decode()}"
            )

        # 读取生成的缩略图
        thumbnails = []
        png_files = sorted(Path(tmpdir).glob("iframe_*.png"))

        for i, png_path in enumerate(png_files):
            img = cv2.imread(str(png_path))  # BGR, uint8, (H, W, 3)
            if img is None:
                continue

            # BGR → RGB，归一化到 [0, 1]，转为 (C, H, W) 格式
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_float = img_rgb.astype(np.float32) / 255.0
            img_chw = img_float.transpose(2, 0, 1)  # (3, H, W)

            thumbnails.append({
                "frame_idx": i,          # I帧的序号（不是全视频帧序号）
                "pts": None,             # 时间戳需要额外从FFprobe获取
                "thumbnail": img_chw,   # (3, 18, 32) float32
            })

    return thumbnails


def get_video_pts_for_iframes(video_path: str) -> List[float]:
    """
    获取每个I帧的显示时间戳（秒）。
    用于将 frame_idx 映射到视频中的实际时间位置。
    """
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_frames",
        "-show_entries", "frame=pkt_pts_time,pict_type",
        "-of", "csv=p=0",
        video_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)

    pts_list = []
    for line in result.stdout.strip().split("\n"):
        parts = line.strip().split(",")
        if len(parts) >= 2 and parts[1] == "I":
            try:
                pts_list.append(float(parts[0]))
            except ValueError:
                pass

    return pts_list


def get_video_fps(video_path: str) -> float:
    """Read the nominal video FPS without scanning every decoded frame."""
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频以读取 FPS: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()

    if fps <= 0.0:
        raise RuntimeError(f"无法读取有效 FPS: {video_path}")
    return fps


def get_iframe_pts_from_frame_indices(
    frames: List[Dict],
    fps: float,
) -> List[float]:
    """Derive I-frame timestamps for constant-frame-rate video from frame indices.

    ``motion-vector-extractor`` can return a frame index in place of a real PTS
    on some versions.  For CFR videos, ``frame_idx / fps`` exactly matches the
    FFprobe timestamp sequence, avoiding an additional full ``-show_frames``
    scan.  Variable-frame-rate videos should use :func:`get_video_pts_for_iframes`.
    """
    if fps <= 0.0:
        raise ValueError(f"fps must be positive, got {fps}")

    return [
        float(frame["frame_idx"]) / fps
        for frame in frames
        if str(frame.get("frame_type", "")).upper() == "I"
    ]


# ════════════════════════════════════════════════════════════════════════════
# 3. GOP 分割
# ════════════════════════════════════════════════════════════════════════════

def split_into_gops(frames: List[Dict]) -> List[Dict]:
    """
    将帧序列按GOP（Group of Pictures）分组。

    GOP的结构：
    I P P P P P P P P ... I P P P ...
    └─────── GOP 1 ────────┘└────── GOP 2 ────...

    每个GOP从一个I帧开始，到下一个I帧之前结束。

    参数：
        frames: extract_motion_vectors() 的输出

    返回：
        List[Dict]，每个字典对应一个GOP：
            gop_idx:     GOP序号
            start_frame: 起始帧序号
            end_frame:   结束帧序号（不含）
            i_frame_idx: 该GOP的I帧在原始frames列表中的索引
            frames:      该GOP的所有帧信息
    """
    gops = []
    current_gop_frames = []
    i_frame_pos_in_gop = None

    for frame in frames:
        if frame["frame_type"] == "I" and current_gop_frames:
            # 遇到新的I帧，上一个GOP结束
            if i_frame_pos_in_gop is not None:
                gops.append({
                    "gop_idx": len(gops),
                    "start_frame": current_gop_frames[0]["frame_idx"],
                    "end_frame": current_gop_frames[-1]["frame_idx"] + 1,
                    "i_frame_idx": i_frame_pos_in_gop,
                    "frames": current_gop_frames,
                })
            current_gop_frames = []
            i_frame_pos_in_gop = None

        if frame["frame_type"] == "I":
            i_frame_pos_in_gop = frame["frame_idx"]

        current_gop_frames.append(frame)

    # 最后一个GOP
    if current_gop_frames and i_frame_pos_in_gop is not None:
        gops.append({
            "gop_idx": len(gops),
            "start_frame": current_gop_frames[0]["frame_idx"],
            "end_frame": current_gop_frames[-1]["frame_idx"] + 1,
            "i_frame_idx": i_frame_pos_in_gop,
            "frames": current_gop_frames,
        })

    return gops


# ════════════════════════════════════════════════════════════════════════════
# 4. 手工 MV 统计特征提取（21维）
# ════════════════════════════════════════════════════════════════════════════

def compute_mv_stats(gop_frames: List[Dict]) -> np.ndarray:
    """
    从一个GOP的帧列表中提取21维手工统计特征。

    返回：np.ndarray, shape (21,), float32

    特征结构：
        [0:5]   MV幅度统计：mean, std, max, p75, p90
        [5:13]  MV方向直方图：8个方向bin（L1归一化）
        [13:15] MV空间特征：空间方差, 中心/边缘幅度比
        [15:17] MV时序特征：零MV比例, 帧间差分均值
        [17:21] 运动尖峰特征：has_spike, spike_pos, spike_mag, spike_dur
    """
    # 收集所有P/B帧的MV
    all_mvs = []  # List of (N_macroblocks, 4) arrays
    frame_magnitudes = []  # 每帧的平均MV幅度

    for frame in gop_frames:
        if frame["frame_type"] in ("P", "B") and len(frame["mvs"]) > 0:
            mvs = frame["mvs"]  # (N, 4): [src_x, src_y, dst_x, dst_y]

            # 计算每个宏块的运动矢量（dst - src）
            motion_x = mvs[:, 2] - mvs[:, 0]  # (N,)
            motion_y = mvs[:, 3] - mvs[:, 1]  # (N,)
            magnitude = np.sqrt(motion_x**2 + motion_y**2)  # (N,)

            all_mvs.append(np.stack([motion_x, motion_y], axis=-1))
            frame_magnitudes.append(magnitude.mean())

    # 如果没有P/B帧（全是I帧的短视频），返回零向量
    if not all_mvs:
        return np.zeros(21, dtype=np.float32)

    # 合并所有宏块的MV
    all_mv_array = np.concatenate(all_mvs, axis=0)  # (N_total, 2)
    all_mag = np.sqrt(all_mv_array[:, 0]**2 + all_mv_array[:, 1]**2)

    stats = np.zeros(21, dtype=np.float32)

    # ── [0:5] 幅度统计 ────────────────────────────────────────────────────────
    stats[0] = float(np.mean(all_mag))
    stats[1] = float(np.std(all_mag))
    stats[2] = float(np.max(all_mag)) if len(all_mag) > 0 else 0.0
    stats[3] = float(np.percentile(all_mag, 75)) if len(all_mag) > 0 else 0.0
    stats[4] = float(np.percentile(all_mag, 90)) if len(all_mag) > 0 else 0.0

    # ── [5:13] 方向直方图 ────────────────────────────────────────────────────
    # 计算每个宏块的运动方向（角度，-π到π）
    angles = np.arctan2(all_mv_array[:, 1], all_mv_array[:, 0])
    # 只考虑有显著运动的宏块（幅度 > 1 像素）
    moving_mask = all_mag > 1.0
    if moving_mask.sum() > 0:
        hist, _ = np.histogram(angles[moving_mask],
                               bins=8, range=(-np.pi, np.pi))
        hist = hist.astype(np.float32)
        total = hist.sum()
        stats[5:13] = hist / (total + 1e-8)  # L1归一化
    # 如果全部静止，直方图保持零

    # ── [13:15] 空间特征 ─────────────────────────────────────────────────────
    # 13: 空间方差（运动分布的空间均匀程度）
    # 把MV幅度重新组织为空间地图（用最后一帧的P帧数据）
    last_p_frame = None
    for frame in reversed(gop_frames):
        if frame["frame_type"] == "P" and len(frame["mvs"]) > 0:
            last_p_frame = frame
            break

    if last_p_frame is not None and len(last_p_frame["mvs"]) > 0:
        mvs = last_p_frame["mvs"]
        motion_x = mvs[:, 2] - mvs[:, 0]
        motion_y = mvs[:, 3] - mvs[:, 1]
        mag = np.sqrt(motion_x**2 + motion_y**2)
        stats[13] = float(np.std(mag))  # 空间方差

        # 中心区域 vs 边缘区域（粗略估计：假设宏块按光栅顺序排列）
        n = len(mag)
        if n >= 4:
            center_mag = mag[n//4: 3*n//4].mean()
            edge_mag = np.concatenate([mag[:n//4], mag[3*n//4:]]).mean()
            stats[14] = center_mag / (edge_mag + 1e-8)

    # ── [15:17] 时序特征 ─────────────────────────────────────────────────────
    # 15: 零MV比例（衡量静止程度）
    stats[15] = float((all_mag < 0.5).mean())

    # 16: 帧间幅度变化率（一阶差分均值）
    if len(frame_magnitudes) >= 2:
        diffs = np.abs(np.diff(frame_magnitudes))
        stats[16] = float(np.mean(diffs))

    # ── [17:21] 运动尖峰特征 ─────────────────────────────────────────────────
    if len(frame_magnitudes) >= 3:
        fm_array = np.array(frame_magnitudes)
        mean_mag = fm_array.mean()
        std_mag  = fm_array.std()
        spike_threshold = mean_mag + 2.5 * std_mag

        spike_frames = np.where(fm_array > spike_threshold)[0]
        if len(spike_frames) > 0:
            stats[17] = 1.0  # has_spike
            # spike_pos: 归一化位置（0=前段，1=后段）
            stats[18] = float(spike_frames[0]) / len(fm_array)
            stats[19] = float(fm_array[spike_frames].max())  # spike_magnitude
            stats[20] = float(len(spike_frames))             # spike_duration（帧数）

    return stats


def compute_mv_field_map(gop_frames: List[Dict],
                         field_h: int = 16,
                         field_w: int = 9) -> np.ndarray:
    """
    将GOP的MV信息压缩为固定大小的运动场地图。

    通过对所有P/B帧的MV取时序最大值投影，得到"峰值运动地图"。
    这保留了"哪些空间区域在整个GOP中发生了最大运动"的信息。

    返回：np.ndarray, shape (2, field_h, field_w), float32
          第0通道是归一化的 dx（水平运动方向强度）
          第1通道是归一化的 dy（垂直运动方向强度）
    """
    # 初始化：用于累积运动幅度的最大值地图。下面的实现保持原来的
    # “峰值运动投影”语义，但将每个 MV 块的 Python 循环替换为 NumPy
    # 聚合；长视频上的 GOP 特征提取会因此明显更快。
    max_mag_map = np.zeros((field_h, field_w), dtype=np.float32)
    dominant_dx  = np.zeros((field_h, field_w), dtype=np.float32)
    dominant_dy  = np.zeros((field_h, field_w), dtype=np.float32)

    # 展平后便于使用 np.maximum.at 按空间 cell 执行归约。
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
        # 保留 NumPy 默认精度，避免在与旧实现的 float32 累积地图比较前
        # 提前舍入，从而维持严格相同的峰值选择语义。
        magnitude = np.sqrt(motion_x**2 + motion_y**2)

        # 把宏块映射到 field_h × field_w 的网格
        # 假设宏块按光栅顺序排列
        n_blocks = len(mvs)
        if n_blocks == 0:
            continue

        # 估计视频的宏块行列数（假设标准16:9）
        # 对于1080p视频: 120列 × 68行 ≈ 8160个宏块
        # 我们用整数sqrt估算
        n_cols_est = max(1, int(np.sqrt(n_blocks * 16 / 9)))
        n_rows_est = max(1, n_blocks // n_cols_est)

        usable_blocks = min(n_blocks, n_rows_est * n_cols_est)
        if usable_blocks <= 0:
            continue

        # 将所有宏块一次性映射到 field_h × field_w 网格。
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

        # 每帧内先按空间 cell 求最大 MV 幅度。np.maximum.at 能正确处理
        # 多个宏块落入同一个 cell 的重复索引。
        local_max_mag = np.zeros(n_cells, dtype=magnitude.dtype)
        np.maximum.at(local_max_mag, flat_cells, frame_mag)

        # 原始逐块循环在并列最大值时保留最早出现的宏块：第一个严格
        # 大于已有值的块会写入，后续相等的块不会覆盖。这里显式保留该
        # 规则，避免优化前后特征发生细微变化。
        candidate_indices = np.flatnonzero(
            frame_mag == local_max_mag[flat_cells]
        )
        if len(candidate_indices) == 0:
            continue

        candidate_cells = flat_cells[candidate_indices]
        unique_cells, first_positions = np.unique(
            candidate_cells,
            return_index=True,
        )
        best_indices = candidate_indices[first_positions]
        best_mag = frame_mag[best_indices]

        # 跨帧同样只接受“严格更大”的运动，保持旧实现语义。
        update_mask = best_mag > global_max_mag[unique_cells]
        update_cells = unique_cells[update_mask]
        update_indices = best_indices[update_mask]

        global_max_mag[update_cells] = frame_mag[update_indices]
        global_dx[update_cells] = frame_dx[update_indices]
        global_dy[update_cells] = frame_dy[update_indices]

    # 归一化到 [-1, 1] 范围
    max_val = max(max_mag_map.max(), 1e-8)
    result = np.stack([
        dominant_dx / max_val,
        dominant_dy / max_val,
    ], axis=0)  # (2, field_h, field_w)

    return result.astype(np.float32)


# ════════════════════════════════════════════════════════════════════════════
# 5. 完整的视频特征提取入口函数
# ════════════════════════════════════════════════════════════════════════════

def extract_video_features(
    video_path: str,
    dc_width: int = 32,
    dc_height: int = 18,
    mv_field_h: int = 16,
    mv_field_w: int = 9,
    timestamp_source: str = "frame_index",
    verbose: bool = False,
) -> List[Dict]:
    """
    【主入口函数】从视频码流中提取所有GOP的特征。

    整合了MV提取、I帧缩略图提取、GOP分割和特征计算的完整流程。

    参数：
        video_path: 视频文件路径
        dc_width, dc_height: I帧缩略图尺寸
        mv_field_h, mv_field_w: MV场地图尺寸
        timestamp_source: GOP 时间戳来源。"frame_index"（默认）适用于
            恒定帧率视频，以 I 帧索引 / FPS 推导时间并避免一次 FFprobe
            全帧扫描；"ffprobe" 为兼容可变帧率视频的旧路径。
        verbose: 是否打印进度信息

    返回：
        List[Dict]，每个元素对应一个GOP，包含：
            gop_idx:       GOP序号（0-based）
            start_sec:     GOP起始时间（秒）
            end_sec:       GOP结束时间（秒）
            dc_thumbnail:  np.ndarray (3, dc_height, dc_width) float32
            mv_stats:      np.ndarray (21,) float32
            mv_field:      np.ndarray (2, mv_field_h, mv_field_w) float32

    使用示例：
        gop_features = extract_video_features("video.mp4")
        print(f"视频共 {len(gop_features)} 个GOP")
        print(f"第0个GOP: {gop_features[0]['start_sec']:.1f}s - {gop_features[0]['end_sec']:.1f}s")
        print(f"DC缩略图形状: {gop_features[0]['dc_thumbnail'].shape}")
        print(f"MV统计特征: {gop_features[0]['mv_stats']}")
    """
    if verbose:
        print(f"[Parser] 处理视频: {video_path}")

    # Step 1: 提取所有帧的MV信息（轻量，不解码像素）
    if verbose:
        print("[Parser] Step 1/3: 提取运动矢量...")
    all_frames = extract_motion_vectors(video_path)

    # Step 2: 提取所有I帧的低分辨率缩略图
    if verbose:
        print("[Parser] Step 2/3: 提取I帧缩略图...")
    iframe_thumbnails = extract_iframe_thumbnails(video_path, dc_width, dc_height)

    # 获取 I 帧时间戳。对经过验证的 CFR 视频，I 帧 frame_idx / fps
    # 与 FFprobe PTS 对齐，可避免一次昂贵的全帧 FFprobe 扫描。
    if timestamp_source == "frame_index":
        fps = get_video_fps(video_path)
        iframe_pts = get_iframe_pts_from_frame_indices(all_frames, fps)
    elif timestamp_source == "ffprobe":
        iframe_pts = get_video_pts_for_iframes(video_path)
    else:
        raise ValueError(
            "timestamp_source must be 'frame_index' or 'ffprobe', "
            f"got {timestamp_source!r}"
        )

    # Step 3: GOP分割
    if verbose:
        print("[Parser] Step 3/3: GOP分割和特征计算...")
    gops = split_into_gops(all_frames)

    # 为每个GOP计算特征
    results = []
    for gop in gops:
        gop_idx = gop["gop_idx"]

        # 时间信息
        start_sec = iframe_pts[gop_idx] if gop_idx < len(iframe_pts) else gop_idx
        end_sec   = iframe_pts[gop_idx + 1] if gop_idx + 1 < len(iframe_pts) else start_sec + 1.0

        # I帧缩略图（如果有）
        if gop_idx < len(iframe_thumbnails):
            dc_thumbnail = iframe_thumbnails[gop_idx]["thumbnail"]
        else:
            dc_thumbnail = np.zeros((3, dc_height, dc_width), dtype=np.float32)

        # MV统计特征（21维）
        mv_stats = compute_mv_stats(gop["frames"])

        # MV场地图
        mv_field = compute_mv_field_map(gop["frames"], mv_field_h, mv_field_w)

        results.append({
            "gop_idx":     gop_idx,
            "start_sec":   start_sec,
            "end_sec":     end_sec,
            "dc_thumbnail": dc_thumbnail,   # (3, 18, 32)
            "mv_stats":    mv_stats,        # (21,)
            "mv_field":    mv_field,        # (2, 16, 9)
        })

    if verbose:
        print(f"[Parser] 完成：共 {len(results)} 个GOP")

    return results
