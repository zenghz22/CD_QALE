"""
config.py — 全局超参数配置
==============================
所有超参数都集中在这里，方便修改。
新手提示：修改实验参数只需要改这一个文件。
"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class EncoderConfig:
    """网络A（CD-Encoder）的配置"""

    # ── I帧分支 ──────────────────────────────────────────────────────────────
    # 低分辨率近似图的尺寸（宽×高）
    # 从原始DC系数（480×270）池化到这个尺寸
    dc_img_width: int = 32
    dc_img_height: int = 18
    dc_channels: int = 3          # Y + Cb + Cr 三通道

    # DCConvEncoder 各卷积层的输出通道数
    dc_conv_channels: List[int] = field(default_factory=lambda: [32, 64, 128])
    dc_out_dim: int = 128          # DCConvEncoder最终输出维度

    # ── MV分支 ───────────────────────────────────────────────────────────────
    mv_stats_dim: int = 21         # 手工统计特征维度（17基础 + 4尖峰信息）
    mv_field_h: int = 16           # 运动场空间尺寸（宏块级，下采样后）
    mv_field_w: int = 9
    mv_field_channels: int = 2     # dx, dy 两通道
    mv_learned_dim: int = 60       # 卷积学习的运动特征维度
    mv_out_dim: int = 81           # 81 = 21(手工) + 60(学习)

    # ── 融合与时序聚合 ────────────────────────────────────────────────────────
    fusion_out_dim: int = 256      # 每个GOP的融合特征维度
    temporal_window: int = 3       # 时序窗口大小（3个连续GOP）
    temporal_heads: int = 4        # 时序聚合的注意力头数
    final_dim: int = 256           # 网络A最终输出维度（每个clip的语义向量）

    # ── CLIP对齐投影头（仅训练时使用，推理时丢弃）────────────────────────────
    clip_dim: int = 512            # CLIP embedding维度（CLIP ViT-B/32）
    align_proj_dim: int = 512      # 对齐投影头输出维度


@dataclass
class RouterConfig:
    """网络B（Query-Adaptive Router）的配置"""

    # ── 文本塔 ────────────────────────────────────────────────────────────────
    clip_model_name: str = "ViT-B/32"
    text_proj_dim: int = 256       # CLIP 512d → 256d 投影

    # ── 视频适配层 ────────────────────────────────────────────────────────────
    video_adapt_dim: int = 256     # 输入输出都是256d（残差结构）

    # ── 打分头 ────────────────────────────────────────────────────────────────
    # 交互特征维度: [v ; q ; v⊙q ; |v-q|] = 4 × 256 = 1024
    interaction_dim: int = 1024
    scoring_hidden: List[int] = field(default_factory=lambda: [256, 64])


@dataclass
class TrainConfig:
    """训练配置"""

    # ── 数据 ──────────────────────────────────────────────────────────────────
    data_root: str = "/home/zenghanzhang/cd_qale/verify_videos"    # 离线提取的特征存放目录
    oracle_file: str = "/home/zenghanzhang/cd_qale/verify_videos/oracle_labels.json"  # Oracle标签文件

    # ── 阶段1+2：预训练编码器（自监督，不需要QA标注）────────────────────────
    pretrain_batch_size: int = 256
    pretrain_lr: float = 1e-3
    pretrain_weight_decay: float = 1e-4
    pretrain_epochs: int = 10
    pretrain_temperature: float = 0.07   # InfoNCE温度参数

    # ── 阶段3：训练路由网络（有监督）─────────────────────────────────────────
    router_batch_size: int = 32
    router_lr: float = 3e-4
    router_weight_decay: float = 1e-4
    router_epochs: int = 30
    warmup_steps: int = 500

    # 负样本配置
    n_neg_per_pos: int = 12        # 每个正样本配12个负样本
    neg_ratio_easy: float = 0.25   # Easy negatives 比例
    neg_ratio_hard: float = 0.33   # Hard negatives 比例
    neg_ratio_tadj: float = 0.25   # Time-adjacent 比例
    neg_ratio_sem: float = 0.17    # Semantic negatives 比例

    # 课程学习：各阶段开始引入的 epoch
    hard_neg_start_epoch: int = 6
    tadj_neg_start_epoch: int = 16
    sem_neg_start_epoch: int = 26
    listnet_start_epoch: int = 26

    # Loss权重
    w_listnet: float = 0.3
    w_align: float = 0.1

    # 联合微调（阶段3后半段解冻网络A后两层）
    joint_finetune_epoch: int = 21
    joint_finetune_lr: float = 3e-5

    # ── 设备 ─────────────────────────────────────────────────────────────────
    device: str = "cuda"           # "cuda" 或 "cpu"
    num_workers: int = 4
    seed: int = 42

    # ── 保存 ─────────────────────────────────────────────────────────────────
    checkpoint_dir: str = "checkpoints"
    save_every: int = 5            # 每5个epoch保存一次


@dataclass
class InferenceConfig:
    """推理配置"""
    top_k: int = 10                # 选出最相关的前K个GOP送去解码
    min_k: int = 5                 # 最少选K个（即使分数都很低）
    score_threshold: float = 0.3   # 低于此分数的GOP不选（即使在top-K内）
    gop_duration_sec: float = 1.0  # 每个GOP的时长（秒）


# ── 全局单例，直接 import 使用 ─────────────────────────────────────────────────
ENC_CFG = EncoderConfig()
RTR_CFG = RouterConfig()
TRN_CFG = TrainConfig()
INF_CFG = InferenceConfig()
