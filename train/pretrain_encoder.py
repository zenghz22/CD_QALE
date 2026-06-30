"""
train/pretrain_encoder.py — 阶段1+2：预训练CD-Encoder
=======================================================
本脚本训练网络A（CDEncoder），分两个阶段：

  阶段1: 视觉-CLIP对齐（Visual Alignment）
         目标：让DC特征 → CLIP visual embedding 方向对齐
         损失：InfoNCE（对比学习）
         数据：不需要任何标注！只需要视频和CLIP特征

  阶段2: 运动-语义变化对齐（Motion Alignment）
         目标：让MV特征 → ΔCLIP变化方向对齐
         损失：InfoNCE（对比学习）
         数据：同上，不需要标注

运行方式：
    python train/pretrain_encoder.py

新手提示：
  - 这是自监督学习：用视频自身的信息作为监督信号，不需要人工标注
  - CLIP是我们的"老师"，提供语义目标
  - CDEncoder是"学生"，学习从低质量信号（DC/MV）近似老师的输出
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm import tqdm
import json
from pathlib import Path
import numpy as np

from config import ENC_CFG, TRN_CFG
from models.network_a import CDEncoder
from models.losses import InfoNCELoss, MotionAlignLoss
from data.dataset import make_pretrain_loader


# ════════════════════════════════════════════════════════════════════════════
# 离线CLIP目标特征预计算（运行一次，之后从缓存读取）
# ════════════════════════════════════════════════════════════════════════════

def precompute_clip_targets(data_root: str, device: str = "cuda"):
    """
    【第一步：离线预计算】
    用CLIP ViT-B/32提取所有I帧的visual embedding，
    保存为HDF5文件供训练使用。

    只需运行一次！之后训练从缓存读取，不再重复计算。

    参数：
        data_root: 数据根目录（包含features/子目录）

    代价：
        每张I帧约 5ms（A100 GPU）
        100K视频 × 100 GOP = 1000万I帧 ≈ 14小时
        但大多数研究场景下数据量远小于此
    """
    import clip
    import h5py
    from data.bitstream_parser import load_gop_features

    print("=" * 60)
    print("离线预计算 CLIP 目标特征")
    print("=" * 60)

    # 加载CLIP
    clip_model, clip_preprocess = clip.load("ViT-B/32", device=device)
    clip_model.eval()

    feat_dir = Path(data_root) / "features"
    clip_dir = Path(data_root) / "clip_targets"
    clip_dir.mkdir(exist_ok=True)

    video_files = sorted(feat_dir.glob("*.h5"))
    print(f"找到 {len(video_files)} 个视频的特征文件")

    for video_h5 in tqdm(video_files, desc="处理视频"):
        video_id  = video_h5.stem
        save_path = clip_dir / f"{video_id}.h5"

        if save_path.exists():
            continue  # 已经计算过，跳过

        feats = load_gop_features(str(video_h5))
        dc_thumbnails = feats["dc_thumbnails"]  # (N, 3, 18, 32)
        n_gops = len(dc_thumbnails)

        clip_feats  = np.zeros((n_gops, 512), dtype=np.float32)
        delta_clips = np.zeros((n_gops, 512), dtype=np.float32)

        with torch.no_grad():
            for i in range(n_gops):
                # 将32×18的近似图像上采样到CLIP所需的224×224
                img_tensor = torch.tensor(dc_thumbnails[i]).unsqueeze(0).to(device)
                img_224 = torch.nn.functional.interpolate(
                    img_tensor, size=(224, 224), mode="bilinear", align_corners=False
                )
                # CLIP归一化
                mean = torch.tensor([0.48145466, 0.4578275, 0.40821073],
                                     device=device).view(1, 3, 1, 1)
                std  = torch.tensor([0.26862954, 0.26130258, 0.27577711],
                                     device=device).view(1, 3, 1, 1)
                img_norm = (img_224 - mean) / std

                # CLIP visual encoding
                feat = clip_model.encode_image(img_norm).float()
                clip_feats[i] = feat.cpu().numpy()

        # 计算ΔCLIP（相邻I帧CLIP特征的差向量）
        for i in range(n_gops):
            if i + 1 < n_gops:
                delta = clip_feats[i + 1] - clip_feats[i]
            else:
                delta = np.zeros(512, dtype=np.float32)
            # L2归一化
            norm = np.linalg.norm(delta)
            delta_clips[i] = delta / (norm + 1e-8)

        # 保存
        with h5py.File(save_path, 'w') as f:
            f.create_dataset("clip_feats",  data=clip_feats)
            f.create_dataset("delta_clips", data=delta_clips)

    print(f"CLIP目标特征已保存到: {clip_dir}")


# ════════════════════════════════════════════════════════════════════════════
# 训练工具函数
# ════════════════════════════════════════════════════════════════════════════

def make_optimizer_and_scheduler(model: CDEncoder,
                                  n_samples: int,
                                  cfg=TRN_CFG):
    """
    创建优化器和学习率调度器。

    调度策略：
        前1000步：线性warmup（从0到目标lr）
        之后：Cosine退火（从目标lr平滑降到min_lr）

    这个策略比固定lr稳定得多：
    - warmup防止训练初期梯度爆炸
    - cosine退火让模型在训练后期精细调整
    """
    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg.pretrain_lr,
        weight_decay=cfg.pretrain_weight_decay,
        betas=(0.9, 0.98),  # Adam的动量参数，0.98比默认0.999更适合对比学习
    )

    steps_per_epoch = n_samples // cfg.pretrain_batch_size
    total_steps     = steps_per_epoch * cfg.pretrain_epochs
    warmup_steps    = min(1000, total_steps // 10)

    # 线性warmup
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.01,  # 从1%的lr开始
        end_factor=1.0,
        total_iters=warmup_steps
    )
    # Cosine退火
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_steps - warmup_steps,
        eta_min=cfg.pretrain_lr * 0.01,  # 最小lr = 初始lr的1%
    )
    # 组合：先warmup，再cosine
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_steps]
    )

    return optimizer, scheduler


class MetricTracker:
    """简单的指标追踪器，记录训练过程中的各项指标"""

    def __init__(self, names: list):
        self.names = names
        self.reset()

    def reset(self):
        self.totals = {n: 0.0 for n in self.names}
        self.counts = {n: 0 for n in self.names}

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if k in self.totals:
                self.totals[k] += float(v)
                self.counts[k] += 1

    def avg(self, name: str) -> float:
        c = self.counts[name]
        return self.totals[name] / c if c > 0 else 0.0

    def summary(self) -> str:
        parts = [f"{n}={self.avg(n):.4f}" for n in self.names]
        return "  ".join(parts)


def save_checkpoint(model, optimizer, epoch, metrics, save_dir, name):
    """保存训练检查点"""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"{name}_epoch{epoch:03d}.pt")
    torch.save({
        "epoch":       epoch,
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict(),
        "metrics":     metrics,
    }, path)
    print(f"  [保存] {path}")
    return path


# ════════════════════════════════════════════════════════════════════════════
# 阶段1：视觉-CLIP对齐训练
# ════════════════════════════════════════════════════════════════════════════

def train_visual_alignment(model: CDEncoder,
                            dataloader,
                            cfg=TRN_CFG,
                            device="cuda") -> CDEncoder:
    """
    阶段1：训练DCConvEncoder + GOPFusion对齐CLIP visual embedding。

    每个训练步骤：
    1. 取一个batch的(dc_imgs, mv_stats, mv_fields, clip_target)
    2. 前向传播：dc_imgs → CDEncoder → 256维 → 投影 → 512维
    3. 计算InfoNCE loss（预测向量 vs CLIP目标）
    4. 反向传播，更新参数
    """
    print("\n" + "=" * 60)
    print("阶段1：视觉-CLIP对齐预训练")
    print(f"  Batch size: {cfg.pretrain_batch_size}")
    print(f"  Epochs:     {cfg.pretrain_epochs}")
    print(f"  LR:         {cfg.pretrain_lr}")
    print("=" * 60)

    model = model.to(device)
    model.train()

    loss_fn   = InfoNCELoss(temperature=cfg.pretrain_temperature)
    optimizer, scheduler = make_optimizer_and_scheduler(
        model, len(dataloader.dataset), cfg
    )

    history = []

    for epoch in range(1, cfg.pretrain_epochs + 1):
        metrics = MetricTracker(["loss", "recall@1"])
        model.train()

        pbar = tqdm(dataloader,
                    desc=f"[阶段1 Epoch {epoch:02d}/{cfg.pretrain_epochs}]",
                    ncols=100)

        for batch in pbar:
            # ── 数据移到GPU ────────────────────────────────────────────────
            dc_imgs    = batch["dc_imgs"].to(device)       # (B, 3, 3, 18, 32)
            mv_stats   = batch["mv_stats"].to(device)      # (B, 3, 21)
            mv_fields  = batch["mv_fields"].to(device)     # (B, 3, 2, 16, 9)
            clip_tgts  = batch["clip_target"].to(device)   # (B, 512)

            # ── 前向传播 ────────────────────────────────────────────────────
            # return_projections=True：同时返回用于对齐的投影向量
            _, v_proj, _ = model(
                dc_imgs, mv_stats, mv_fields,
                return_projections=True
            )
            # v_proj: (B, 512)，经过L2归一化

            # ── 计算损失 ────────────────────────────────────────────────────
            loss = loss_fn(v_proj, clip_tgts)

            # ── 反向传播 ────────────────────────────────────────────────────
            optimizer.zero_grad()
            loss.backward()
            # 梯度裁剪：防止梯度爆炸（训练不稳定的常见原因）
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            # ── 计算Recall@1（评估指标）───────────────────────────────────
            with torch.no_grad():
                # 在这个batch内，每个预测是否能检索到正确的目标
                sim = v_proj @ clip_tgts.T  # (B, B)
                pred_idx = sim.argmax(dim=1)  # (B,)
                correct  = (pred_idx == torch.arange(len(v_proj), device=device))
                recall_1 = correct.float().mean().item()

            metrics.update(loss=loss.item(), **{"recall@1": recall_1})
            pbar.set_postfix({
                "loss": f"{metrics.avg('loss'):.4f}",
                "R@1":  f"{metrics.avg('recall@1'):.3f}",
                "lr":   f"{scheduler.get_last_lr()[0]:.2e}",
            })

        # 每个epoch结束，打印汇总
        print(f"  Epoch {epoch}: {metrics.summary()}")
        history.append({"epoch": epoch, **{n: metrics.avg(n) for n in metrics.names}})

        # 定期保存
        if epoch % cfg.save_every == 0:
            save_checkpoint(model, optimizer, epoch,
                             metrics.totals, cfg.checkpoint_dir,
                             "encoder_phase1")

    # 保存最终模型
    save_checkpoint(model, optimizer, cfg.pretrain_epochs,
                     {}, cfg.checkpoint_dir, "encoder_phase1_final")

    # 保存训练历史
    hist_path = os.path.join(cfg.checkpoint_dir, "phase1_history.json")
    with open(hist_path, 'w') as f:
        json.dump(history, f, indent=2)

    return model


# ════════════════════════════════════════════════════════════════════════════
# 阶段2：运动-语义变化对齐训练
# ════════════════════════════════════════════════════════════════════════════

def train_motion_alignment(model: CDEncoder,
                            dataloader,
                            cfg=TRN_CFG,
                            device="cuda") -> CDEncoder:
    """
    阶段2：训练MVEncoder对齐ΔCLIP方向。

    在阶段1完成的基础上，这一阶段：
    - 冻结DCConvEncoder和GOPFusion（已经学好了）
    - 只更新MVEncoder + motion_proj对齐头
    - 目标：MV特征的方向 ≈ CLIP变化的方向
    """
    print("\n" + "=" * 60)
    print("阶段2：运动-语义变化对齐训练")
    print("=" * 60)

    model = model.to(device)

    # ── 冻结DC相关模块，只训练MV相关部分 ──────────────────────────────────
    for name, param in model.named_parameters():
        # 只训练mv_encoder和align_head.motion_proj
        if "mv_encoder" in name or "motion_proj" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    print(f"  可训练参数: {n_trainable:,}（其余已冻结）")

    loss_fn   = MotionAlignLoss(temperature=0.1)
    optimizer = optim.AdamW(trainable, lr=cfg.pretrain_lr * 0.5,
                             weight_decay=cfg.pretrain_weight_decay)
    scheduler = CosineAnnealingLR(optimizer,
                                   T_max=len(dataloader) * 5,  # 只训练5个epoch
                                   eta_min=1e-6)

    for epoch in range(1, 6):  # 阶段2只需要5个epoch
        metrics = MetricTracker(["loss"])
        model.train()

        pbar = tqdm(dataloader,
                    desc=f"[阶段2 Epoch {epoch:02d}/05]",
                    ncols=100)

        for batch in pbar:
            dc_imgs   = batch["dc_imgs"].to(device)
            mv_stats  = batch["mv_stats"].to(device)
            mv_fields = batch["mv_fields"].to(device)
            delta_clips = batch["delta_clip"].to(device)   # (B, 512)

            # 前向传播（获取motion projection）
            _, _, m_proj = model(
                dc_imgs, mv_stats, mv_fields,
                return_projections=True
            )
            # m_proj: (B, 512)，MV特征的投影

            loss = loss_fn(m_proj, delta_clips)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()
            scheduler.step()

            metrics.update(loss=loss.item())
            pbar.set_postfix({"loss": f"{metrics.avg('loss'):.4f}"})

        print(f"  Epoch {epoch}: {metrics.summary()}")

    # 解冻所有参数（为阶段3的联合微调做准备）
    for param in model.parameters():
        param.requires_grad = True

    save_checkpoint(model, optimizer, 5,
                     {}, cfg.checkpoint_dir, "encoder_phase2_final")

    return model


# ════════════════════════════════════════════════════════════════════════════
# 主训练流程
# ════════════════════════════════════════════════════════════════════════════

def main():
    import torch
    torch.manual_seed(TRN_CFG.seed)
    np.random.seed(TRN_CFG.seed)

    device = torch.device(TRN_CFG.device
                          if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # ── Step 0: 离线预计算CLIP目标特征（如果还没做）────────────────────────
    clip_target_dir = os.path.join(TRN_CFG.data_root, "clip_targets")
    if not os.path.exists(clip_target_dir) or \
       len(list(Path(clip_target_dir).glob("*.h5"))) == 0:
        print("未找到CLIP目标特征，开始预计算...")
        precompute_clip_targets(TRN_CFG.data_root, device=str(device))
    else:
        print(f"找到CLIP目标特征缓存: {clip_target_dir}")

    # ── Step 1: 构建数据加载器 ───────────────────────────────────────────────
    print("\n加载预训练数据集...")
    dataloader = make_pretrain_loader(
        data_root=TRN_CFG.data_root,
        batch_size=TRN_CFG.pretrain_batch_size,
        num_workers=TRN_CFG.num_workers,
    )
    print(f"数据集大小: {len(dataloader.dataset)} 个训练样本")

    # ── Step 2: 初始化网络A ──────────────────────────────────────────────────
    print("\n初始化 CDEncoder...")
    model = CDEncoder(ENC_CFG)

    # 如果有已保存的阶段1检查点，加载它
    phase1_ckpt = os.path.join(TRN_CFG.checkpoint_dir, "encoder_phase1_final_epoch010.pt")
    if os.path.exists(phase1_ckpt):
        print(f"加载阶段1检查点: {phase1_ckpt}")
        ckpt = torch.load(phase1_ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        print("跳过阶段1，直接进行阶段2")
        model = train_motion_alignment(model, dataloader, device=str(device))
    else:
        # ── Step 3: 阶段1训练 ────────────────────────────────────────────────
        model = train_visual_alignment(model, dataloader, device=str(device))

        # ── Step 4: 阶段2训练 ────────────────────────────────────────────────
        model = train_motion_alignment(model, dataloader, device=str(device))

    print("\n预训练完成！网络A已保存到:", TRN_CFG.checkpoint_dir)
    print("下一步: 运行 python train/train_router.py 训练网络B（路由网络）")


if __name__ == "__main__":
    main()
