"""
train/train_router.py — 阶段3：训练路由网络（网络B）
=====================================================
在网络A预训练完成的基础上，训练网络B（Query-Adaptive Router）。

训练策略：
  - 课程学习：先用简单负样本，再逐步引入困难负样本
  - BPR排序损失：主损失，让正样本GOP排在负样本前面
  - ListNet辅助损失：后期加入，优化整体排序质量
  - 联合微调：后期解冻网络A的后两层，联合优化

运行方式：
    python train/train_router.py

前提：
    已运行 python train/pretrain_encoder.py 完成网络A的预训练
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm import tqdm
import json
import numpy as np
import random
from pathlib import Path
from typing import List, Dict, Tuple, Optional

from config import ENC_CFG, RTR_CFG, TRN_CFG
from models.network_a import CDEncoder
from models.network_b import CDQALERouter
from models.losses import RouterLoss
from data.dataset import make_router_loader


# ════════════════════════════════════════════════════════════════════════════
# 负样本采样策略
# ════════════════════════════════════════════════════════════════════════════

class NegativeSampler:
    """
    负样本采样器，实现课程学习的渐进式负样本策略。

    负样本类型（共12个负样本/正样本）：
        Easy     (3个): 随机采样的GOP，与正样本无关
        Hard     (4个): 与正样本视觉相似但时序位置不对的GOP
        TimeAdj  (3个): 紧邻正样本的前后GOP（时序上"擦肩而过"）
        Semantic (2个): 【简化版】跨视频的随机GOP（模拟跨视频负样本）

    课程学习：
        Epoch 1-5:   只用Easy
        Epoch 6-15:  加入Hard
        Epoch 16-25: 加入TimeAdj
        Epoch 26+:   加入Semantic
    """

    def __init__(self, cfg=TRN_CFG):
        self.cfg = cfg
        self.n_neg = cfg.n_neg_per_pos  # 12

        # 计算各类负样本的数量
        self.n_easy  = int(self.n_neg * cfg.neg_ratio_easy)  # 3
        self.n_hard  = int(self.n_neg * cfg.neg_ratio_hard)  # 4
        self.n_tadj  = int(self.n_neg * cfg.neg_ratio_tadj)  # 3
        self.n_sem   = self.n_neg - self.n_easy - self.n_hard - self.n_tadj  # 2

    def sample(self,
               gop_vectors: torch.Tensor,
               pos_mask:    torch.Tensor,
               epoch:       int) -> torch.Tensor:
        """
        为当前样本采样负样本索引。

        参数：
            gop_vectors: (N, 256) — 所有GOP的语义向量（网络A输出）
            pos_mask:    (N,) bool — 哪些GOP是正样本
            epoch:       当前训练epoch（决定启用哪类负样本）

        返回：
            (K,) int — 负样本GOP的索引列表
        """
        N = len(gop_vectors)
        pos_indices = torch.where(pos_mask)[0].tolist()
        non_pos     = [i for i in range(N) if not pos_mask[i]]

        if not non_pos:
            return torch.tensor([], dtype=torch.long)

        neg_indices = []

        # Easy Negatives：随机采样
        n_easy = min(self.n_easy, len(non_pos))
        easy_negs = random.sample(non_pos, n_easy)
        neg_indices.extend(easy_negs)

        # Hard Negatives（epoch >= hard_neg_start_epoch才启用）
        if epoch >= self.cfg.hard_neg_start_epoch and len(pos_indices) > 0:
            pos_vecs = gop_vectors[pos_indices].mean(0, keepdim=True)  # (1, 256)
            non_pos_vecs = gop_vectors[non_pos]                        # (M, 256)

            # 计算与正样本中心的余弦相似度
            sims = torch.nn.functional.cosine_similarity(
                non_pos_vecs, pos_vecs.expand(len(non_pos), -1), dim=-1
            )  # (M,)

            # 取相似度最高的K个（最像正样本但实际上是负样本的GOP）
            n_hard = min(self.n_hard, len(non_pos))
            hard_idx = sims.topk(n_hard).indices.tolist()
            hard_negs = [non_pos[i] for i in hard_idx]
            neg_indices.extend(hard_negs)

        # Time-Adjacent Negatives（epoch >= tadj_neg_start_epoch才启用）
        if epoch >= self.cfg.tadj_neg_start_epoch:
            tadj = []
            for p in pos_indices:
                for offset in [-2, -1, 1, 2]:
                    candidate = p + offset
                    if (0 <= candidate < N and
                            not pos_mask[candidate] and
                            candidate not in tadj):
                        tadj.append(candidate)

            if tadj:
                n_tadj = min(self.n_tadj, len(tadj))
                tadj_negs = random.sample(tadj, n_tadj)
                neg_indices.extend(tadj_negs)

        # 如果负样本不够，用Easy补足
        while len(neg_indices) < self.n_neg and non_pos:
            extra = random.choice(non_pos)
            if extra not in neg_indices:
                neg_indices.append(extra)

        # 去重并转换为张量
        neg_indices = list(set(neg_indices))[:self.n_neg]
        return torch.tensor(neg_indices, dtype=torch.long)


# ════════════════════════════════════════════════════════════════════════════
# 评估函数
# ════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate_recall(encoder:  CDEncoder,
                    router:   CDQALERouter,
                    dataloader,
                    device:   str,
                    k_ratios: List[float] = [0.1, 0.2, 0.3]) -> Dict[str, float]:
    """
    在验证集上计算 Recall@K%。

    Recall@K%：Oracle帧所在的GOP中，有多少被top-K%的预测覆盖。
    这是路由网络最重要的评估指标。

    返回：
        {"recall@10%": 0.72, "recall@20%": 0.85, "recall@30%": 0.91}
    """
    encoder.eval()
    router.eval()

    recall_totals = {f"recall@{int(k*100)}%": 0.0 for k in k_ratios}
    count = 0

    for batch in tqdm(dataloader, desc="评估", ncols=80, leave=False):
        # 提取该视频的所有GOP的语义向量
        dc_imgs  = batch["dc_imgs"].to(device)    # (N, 3, 3, 18, 32)
        mv_stats = batch["mv_stats"].to(device)   # (N, 3, 21)
        mv_fields = batch["mv_fields"].to(device) # (N, 3, 2, 16, 9)
        pos_mask  = batch["pos_mask"].to(device)  # (N,)
        q_tokens  = batch["query_tokens"].to(device)  # (1, 77)

        N = dc_imgs.size(0)

        # Step 1: 网络A提取GOP语义向量
        # dc_imgs/mv_stats/mv_fields 已经是每个 GOP 的 3-GOP 时序窗口，
        # 形状分别为 (N, 3, 3, 18, 32)、(N, 3, 21)、(N, 3, 2, 16, 9)。
        # 因此这里必须调用 encoder.forward() 做时序聚合，而不是
        # encode_single_gop()；后者只接受单个 GOP 的 4D DC 图像输入。
        gop_vec_chunks = []
        encode_batch_size = 128
        for start in range(0, N, encode_batch_size):
            end = min(start + encode_batch_size, N)
            gop_vec_chunks.append(
                encoder(
                    dc_imgs[start:end],
                    mv_stats[start:end],
                    mv_fields[start:end],
                    return_projections=False,
                )
            )
        gop_vecs = torch.cat(gop_vec_chunks, dim=0)  # (N, 256)        
        
        # Step 2: 网络B计算相关性分数
        scores = router(gop_vecs, q_tokens.unsqueeze(0))  # (N,)

        # Step 3: 计算各K值的Recall
        n_pos = pos_mask.sum().item()
        if n_pos == 0:
            continue

        for k_ratio in k_ratios:
            k = max(1, int(N * k_ratio))
            topk_indices = scores.topk(k).indices  # (k,)
            # 检查Oracle GOP有多少被覆盖
            hit = pos_mask[topk_indices].sum().item()
            recall = hit / n_pos
            key = f"recall@{int(k_ratio*100)}%"
            recall_totals[key] += recall

        count += 1

    # 计算平均
    results = {k: v / max(count, 1) for k, v in recall_totals.items()}
    return results


# ════════════════════════════════════════════════════════════════════════════
# 主训练函数
# ════════════════════════════════════════════════════════════════════════════

def train_router(encoder: CDEncoder,
                  router:  CDQALERouter,
                  train_loader,
                  val_loader,
                  cfg=TRN_CFG,
                  device="cuda"):
    """
    路由网络（网络B）的完整训练流程。

    训练计划：
        Epoch 1-5:   Easy negatives only
        Epoch 6-15:  + Hard negatives
        Epoch 16-25: + Time-Adjacent negatives
        Epoch 21-30: 解冻网络A后两层，联合微调
        Epoch 26-30: + Semantic negatives + ListNet loss
    """
    print("\n" + "=" * 60)
    print("阶段3：训练路由网络（网络B）")
    print(f"  Epochs:       {cfg.router_epochs}")
    print(f"  Router LR:    {cfg.router_lr}")
    print(f"  Joint LR:     {cfg.joint_finetune_lr}（第{cfg.joint_finetune_epoch}epoch开始）")
    print("=" * 60)

    encoder = encoder.to(device)
    router  = router.to(device)

    # 初始阶段：冻结网络A全部参数
    for param in encoder.parameters():
        param.requires_grad = False
    print("网络A已冻结（将在第21epoch解冻后两层）")

    # 初始化各模块
    neg_sampler = NegativeSampler(cfg)
    loss_fn     = RouterLoss(
        w_listnet=cfg.w_listnet,
        w_align=cfg.w_align,
        listnet_start_epoch=cfg.listnet_start_epoch,
    )

    # 创建优化器（只优化网络B的参数）
    router_params = list(router.parameters())
    optimizer_B = optim.AdamW(
        router_params,
        lr=cfg.router_lr,
        weight_decay=cfg.router_weight_decay,
        betas=(0.9, 0.98),
    )

    # 学习率调度
    warmup = LinearLR(optimizer_B, start_factor=0.1,
                       end_factor=1.0, total_iters=cfg.warmup_steps)
    cosine = CosineAnnealingLR(optimizer_B,
                                T_max=len(train_loader) * cfg.router_epochs,
                                eta_min=cfg.router_lr * 0.01)
    scheduler_B = SequentialLR(optimizer_B,
                                schedulers=[warmup, cosine],
                                milestones=[cfg.warmup_steps])

    optimizer_joint = None  # 联合微调的优化器，第21epoch才创建

    best_recall = 0.0
    best_ckpt_path = None
    train_history = []

    for epoch in range(1, cfg.router_epochs + 1):
        print(f"\n{'─'*60}")
        print(f"Epoch {epoch}/{cfg.router_epochs}")

        # ── 课程学习：第21 epoch开始联合微调 ────────────────────────────────
        if epoch == cfg.joint_finetune_epoch:
            print("⚡ 解冻网络A后两层，开始联合微调")
            # 解冻TemporalAggregator和GOPFusion
            for name, param in encoder.named_parameters():
                if "temporal_agg" in name or "gop_fusion" in name:
                    param.requires_grad = True

            joint_params = [p for p in encoder.parameters() if p.requires_grad]
            n_joint = sum(p.numel() for p in joint_params)
            print(f"  解冻参数量: {n_joint:,}")

            optimizer_joint = optim.AdamW(
                joint_params,
                lr=cfg.joint_finetune_lr,
                weight_decay=cfg.router_weight_decay,
            )

        # ── 训练一个epoch ──────────────────────────────────────────────────
        encoder.train()
        router.train()

        epoch_metrics = {
            "loss_total": [], "loss_bpr": [],
            "loss_listnet": [], "loss_align": [],
        }

        pbar = tqdm(train_loader, desc=f"  训练", ncols=100)

        for batch_idx, batch in enumerate(pbar):
            # 数据移到设备
            dc_imgs   = batch["dc_imgs"].to(device)     # (N, 3, 3, 18, 32)
            mv_stats  = batch["mv_stats"].to(device)    # (N, 3, 21)
            mv_fields = batch["mv_fields"].to(device)   # (N, 3, 2, 16, 9)
            q_tokens  = batch["query_tokens"].to(device).unsqueeze(0)  # (1, 77)
            pos_mask  = batch["pos_mask"].to(device)    # (N,)
            soft_lbls = batch["soft_labels"].to(device) # (N,)

            N = dc_imgs.size(0)  # 该视频的GOP数量

            # ── Step 1: 提取GOP语义向量（网络A）──────────────────────────────
            # 对所有N个GOP，分别提取特征
            # 注意：dc_imgs[i] 是第i个GOP的3-GOP时序窗口
            with torch.set_grad_enabled(
                any(p.requires_grad for p in encoder.parameters())
            ):
                gop_vecs_list = []
                for i in range(N):
                    # 每个GOP的时序窗口：(1, 3, 3, 18, 32)
                    v = encoder(
                        dc_imgs[i:i+1],      # (1, 3, 3, 18, 32)
                        mv_stats[i:i+1],     # (1, 3, 21)
                        mv_fields[i:i+1],    # (1, 3, 2, 16, 9)
                        return_projections=False
                    )  # (1, 256)
                    gop_vecs_list.append(v)

                gop_vecs = torch.cat(gop_vecs_list, dim=0)  # (N, 256)

            # ── Step 2: 采样负样本 ─────────────────────────────────────────
            with torch.no_grad():
                neg_indices = neg_sampler.sample(
                    gop_vecs.detach(), pos_mask, epoch
                )  # (K,)

            if len(neg_indices) == 0:
                continue

            # ── Step 3: 网络B打分 ──────────────────────────────────────────
            scores, v_adapted, _ = router(
                gop_vecs, q_tokens, return_embeddings=True
            )  # scores: (N,), v_adapted: (N, 256)

            # ── Step 4: 计算损失 ───────────────────────────────────────────
            loss_dict = loss_fn(
                scores=scores,
                pos_mask=pos_mask,
                neg_indices=neg_indices,
                soft_labels=soft_lbls,
                epoch=epoch,
            )

            loss = loss_dict["total"]

            # ── Step 5: 反向传播 ───────────────────────────────────────────
            optimizer_B.zero_grad()
            if optimizer_joint is not None:
                optimizer_joint.zero_grad()

            loss.backward()

            torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0)
            if optimizer_joint is not None:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in encoder.parameters() if p.requires_grad], 0.5
                )

            optimizer_B.step()
            if optimizer_joint is not None:
                optimizer_joint.step()
            scheduler_B.step()

            # 记录指标
            for k, v in loss_dict.items():
                if f"loss_{k}" in epoch_metrics:
                    epoch_metrics[f"loss_{k}"].append(float(v))

            pbar.set_postfix({
                "BPR":     f"{float(loss_dict['bpr']):.4f}",
                "Total":   f"{float(loss):.4f}",
                "lr":      f"{scheduler_B.get_last_lr()[0]:.2e}",
            })

        # ── 打印epoch汇总 ─────────────────────────────────────────────────
        avg_metrics = {k: np.mean(v) for k, v in epoch_metrics.items() if v}
        print(f"  训练: " + "  ".join(
            f"{k}={v:.4f}" for k, v in avg_metrics.items()
        ))

        # ── 验证集评估 ────────────────────────────────────────────────────
        recall_metrics = evaluate_recall(encoder, router, val_loader, device)
        recall_str = "  ".join(
            f"{k}={v:.4f}" for k, v in recall_metrics.items()
        )
        print(f"  验证: {recall_str}")

        current_recall = recall_metrics.get("recall@20%", 0.0)

        # ── 保存最佳模型 ──────────────────────────────────────────────────
        if current_recall > best_recall:
            best_recall = current_recall
            best_ckpt_path = os.path.join(
                cfg.checkpoint_dir, "router_best.pt"
            )
            torch.save({
                "epoch":           epoch,
                "encoder_state":   encoder.state_dict(),
                "router_state":    router.state_dict(),
                "recall@20%":      best_recall,
                "recall_metrics":  recall_metrics,
            }, best_ckpt_path)
            print(f"  ✨ 新最佳 Recall@20% = {best_recall:.4f}，已保存")

        # 定期保存
        if epoch % cfg.save_every == 0:
            ckpt_path = os.path.join(
                cfg.checkpoint_dir, f"router_epoch{epoch:03d}.pt"
            )
            torch.save({
                "epoch":         epoch,
                "encoder_state": encoder.state_dict(),
                "router_state":  router.state_dict(),
            }, ckpt_path)

        # 记录历史
        epoch_record = {
            "epoch": epoch,
            **avg_metrics,
            **recall_metrics,
        }
        train_history.append(epoch_record)

    # 保存训练历史
    hist_path = os.path.join(cfg.checkpoint_dir, "router_history.json")
    with open(hist_path, 'w') as f:
        json.dump(train_history, f, indent=2)

    print(f"\n训练完成！")
    print(f"最佳 Recall@20% = {best_recall:.4f}")
    print(f"最佳检查点: {best_ckpt_path}")

    return encoder, router


# ════════════════════════════════════════════════════════════════════════════
# 主入口
# ════════════════════════════════════════════════════════════════════════════

def main():
    torch.manual_seed(TRN_CFG.seed)
    np.random.seed(TRN_CFG.seed)
    random.seed(TRN_CFG.seed)

    device = torch.device(TRN_CFG.device
                          if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    os.makedirs(TRN_CFG.checkpoint_dir, exist_ok=True)

    # ── 加载网络A（已预训练）────────────────────────────────────────────────
    encoder = CDEncoder(ENC_CFG)

    phase2_ckpt = os.path.join(TRN_CFG.checkpoint_dir,
                                "encoder_phase2_final_epoch005.pt")
    if os.path.exists(phase2_ckpt):
        print(f"加载网络A预训练权重: {phase2_ckpt}")
        ckpt = torch.load(phase2_ckpt, map_location=device)
        encoder.load_state_dict(ckpt["model_state"])
    else:
        print("警告：未找到预训练权重，将从随机初始化开始训练网络B")
        print("建议先运行: python train/pretrain_encoder.py")

    # ── 初始化网络B ──────────────────────────────────────────────────────────
    router = CDQALERouter(RTR_CFG)

    # ── 构建数据加载器 ───────────────────────────────────────────────────────
    oracle_file = TRN_CFG.oracle_file
    if not os.path.exists(oracle_file):
        print(f"错误：未找到Oracle标签文件: {oracle_file}")
        print("请先运行Oracle标签生成脚本生成训练标签")
        print("示例：")
        print("  from data.dataset import generate_oracle_labels")
        print("  generate_oracle_labels(video_list, 'data/oracle_labels.json')")
        return

    print(f"\n加载训练数据...")
    train_loader = make_router_loader(oracle_file, TRN_CFG.data_root,
                                       split="train")
    val_loader   = make_router_loader(oracle_file, TRN_CFG.data_root,
                                       split="val")
    print(f"训练集: {len(train_loader.dataset)} 样本")
    print(f"验证集: {len(val_loader.dataset)} 样本")

    # ── 训练 ─────────────────────────────────────────────────────────────────
    encoder, router = train_router(
        encoder, router, train_loader, val_loader,
        cfg=TRN_CFG, device=str(device)
    )

    print("\n所有训练完成！")
    print("下一步: python inference/pipeline.py 进行推理测试")


if __name__ == "__main__":
    main()
