"""
models/losses.py — 所有损失函数
================================
收录了 CD-QALE 训练中用到的4个损失函数：

  阶段1: InfoNCELoss      — 视觉-CLIP对比对齐
  阶段2: MotionAlignLoss  — 运动-ΔCLIP方向对齐
  阶段3: BPRLoss          — 排序学习（主损失）
  阶段3: ListNetLoss      — 列表级排序（辅助损失）

新手提示：
  - 损失函数（Loss）衡量模型预测与期望的"差距"
  - 训练的目标是让损失值尽量小
  - 梯度下降（反向传播）根据损失梯度调整模型参数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ════════════════════════════════════════════════════════════════════════════
# 1. InfoNCE Loss — 对比学习损失（阶段1+2使用）
# ════════════════════════════════════════════════════════════════════════════

class InfoNCELoss(nn.Module):
    """
    对比学习的核心损失函数，CLIP使用的就是这个。

    【直觉】
    假设一个batch里有N个样本：
    - 正样本对：(预测_i, 目标_i) — 同一个GOP的压缩域特征和CLIP特征
    - 负样本对：(预测_i, 目标_j) 其中 j≠i — 不同GOP的特征

    目标：让正样本对的相似度高于所有负样本对。

    这比MSE更适合"信息有损失"的场景——
    我们的低分辨率DC图无法完美重建CLIP特征（信息丢失了），
    但可以保证"同一场景的DC特征比不同场景更接近对应CLIP特征"。

    参数：
        temperature: 温度系数，控制分布的"尖锐度"
                     小温度(0.07)→分布更尖锐→对负样本惩罚更严
                     大温度(0.3) →分布更平滑→训练更稳定
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self,
                predicted: torch.Tensor,
                targets:   torch.Tensor) -> torch.Tensor:
        """
        predicted: (B, D) — 模型预测（已L2归一化）
        targets:   (B, D) — 目标特征（已L2归一化，如CLIP embedding）
        返回: scalar — 损失值

        数学：
            L = -1/B * Σ_i log[ exp(sim(p_i, t_i)/τ) / Σ_j exp(sim(p_i, t_j)/τ) ]
            其中 sim(a,b) = a·b（点积相似度，因为已L2归一化所以等于余弦相似度）
        """
        # 确保已经L2归一化
        pred = F.normalize(predicted, dim=-1)
        tgt  = F.normalize(targets, dim=-1)

        # 计算所有对的相似度矩阵: (B, B)
        # similarity[i,j] = pred_i 和 target_j 的余弦相似度
        similarity = pred @ tgt.T / self.temperature  # (B, B)

        # 对角线是正样本（pred_i 对应 target_i）
        labels = torch.arange(len(similarity), device=similarity.device)

        # 双向InfoNCE：预测→目标 + 目标→预测
        loss_p2t = F.cross_entropy(similarity,   labels)  # 预测检索目标
        loss_t2p = F.cross_entropy(similarity.T, labels)  # 目标检索预测

        return (loss_p2t + loss_t2p) / 2


# ════════════════════════════════════════════════════════════════════════════
# 2. Motion Alignment Loss — 运动-语义变化对齐（阶段2使用）
# ════════════════════════════════════════════════════════════════════════════

class MotionAlignLoss(nn.Module):
    """
    将MV运动特征对齐到CLIP embedding的"变化方向"。

    【核心思想】
    - 大运动 → CLIP特征应该发生大变化（场景切换）
    - 小运动 → CLIP特征变化应该小（场景稳定）
    - 摄像机平移 → 整体平移，但场景内容不变 → CLIP变化小
    - 物体出现/消失 → CLIP变化大

    通过把MV特征对齐到 ΔCLIP = clip(I帧_t+1) - clip(I帧_t)，
    让MVEncoder学会区分"真实语义变化"和"摄像机运动噪声"。

    额外任务：同时预测"场景变化强度"的标量
    """

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature
        self.infonce = InfoNCELoss(temperature)

    def forward(self,
                mv_proj:        torch.Tensor,
                delta_clip:     torch.Tensor,
                scene_scores:   Optional[torch.Tensor] = None,
                scene_targets:  Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        mv_proj:       (B, 512) — MV特征经过motion_proj投影后的向量
        delta_clip:    (B, 512) — CLIP embedding的变化方向向量（已归一化）
        scene_scores:  (B, 1) — 可选：预测的场景变化强度
        scene_targets: (B, 1) — 可选：真实的场景变化强度（ΔCLIP的L2范数）
        返回: scalar — 损失值
        """
        # 主损失：运动方向 vs CLIP变化方向的对比学习
        loss = self.infonce(mv_proj, delta_clip)

        # 辅助损失：场景变化强度的回归（可选）
        if scene_scores is not None and scene_targets is not None:
            loss_sc = F.mse_loss(scene_scores, scene_targets)
            loss = loss + 0.3 * loss_sc  # 0.3是固定的辅助权重

        return loss


# ════════════════════════════════════════════════════════════════════════════
# 3. BPR Loss — 贝叶斯个性化排序损失（阶段3主损失）
# ════════════════════════════════════════════════════════════════════════════

class BPRLoss(nn.Module):
    """
    贝叶斯个性化排序（Bayesian Personalized Ranking）损失。

    【为什么不用交叉熵？】
    交叉熵对每个GOP独立打分（相关/不相关二分类）。
    但我们的任务是"排序"——正样本GOP排在负样本GOP前面就算成功，
    绝对分数是多少不重要。

    BPR直接优化"正样本分数 > 负样本分数"这个不等式：
        L = -log σ(s_pos - s_neg)
        σ是sigmoid函数，当 s_pos > s_neg 时，loss接近0

    类比：
    不是说"正样本得90分，负样本得10分才对"，
    而是说"正样本比负样本分高就对，差距越大越好"。
    """

    def __init__(self):
        super().__init__()

    def forward(self,
                pos_scores: torch.Tensor,
                neg_scores: torch.Tensor) -> torch.Tensor:
        """
        pos_scores: (B,) 或 (B, n_pos) — 正样本GOP的预测分数
        neg_scores: (B,) 或 (B, n_neg) — 负样本GOP的预测分数
        返回: scalar — 损失值

        使用示例：
            # 假设1个正样本，4个负样本
            pos_s = scores[pos_mask]          # (n_pos,)
            neg_s = scores[neg_indices]       # (n_neg,)

            # 创建所有正负样本对
            # pos_s.unsqueeze(1): (n_pos, 1)
            # neg_s.unsqueeze(0): (1, n_neg)
            # diff: (n_pos, n_neg) — 所有正负对的分数差
            diff = pos_s.unsqueeze(1) - neg_s.unsqueeze(0)

            loss = bpr_loss(pos_s, neg_s)
        """
        # 如果输入是1D的，扩展为矩阵运算
        if pos_scores.dim() == 1:
            pos_scores = pos_scores.unsqueeze(1)  # (n_pos, 1)
        if neg_scores.dim() == 1:
            neg_scores = neg_scores.unsqueeze(0)  # (1, n_neg)

        # 计算所有正负对的分数差: (n_pos, n_neg)
        # diff[i,j] = 第i个正样本的分数 - 第j个负样本的分数
        diff = pos_scores - neg_scores

        # BPR损失：-log σ(diff)
        # 当 diff > 0（正样本分数高），log sigmoid(diff) ≈ 0，损失小
        # 当 diff < 0（负样本分数高），loss 很大，推动模型纠正
        loss = -F.logsigmoid(diff).mean()
        return loss


# ════════════════════════════════════════════════════════════════════════════
# 4. ListNet Loss — 列表级排序损失（阶段3辅助损失）
# ════════════════════════════════════════════════════════════════════════════

class ListNetLoss(nn.Module):
    """
    列表级排序损失，把整个视频的GOP排序当作一个整体优化。

    【BPR vs ListNet的区别】
    BPR：每次比较一对（一个正样本 vs 一个负样本）
    ListNet：一次性优化整个N个GOP的排序列表

    ListNet把"理想分布"和"预测分布"的KL散度作为损失：
        L = KL( P_target || P_predicted )

    其中 P = softmax(scores / temperature) 是归一化后的概率分布。

    类比：
    BPR像是告诉学生"A比B好"，
    ListNet像是给学生看完整的排名表，让他把整体排序学好。
    """

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self,
                pred_scores: torch.Tensor,
                soft_labels: torch.Tensor) -> torch.Tensor:
        """
        pred_scores: (N,) — 模型对N个GOP的预测分数
        soft_labels: (N,) — 软标签（每个GOP的真实重要性，归一化到[0,1]）
                           通常来自Oracle注意力权重的归一化

        返回: scalar — 损失值

        软标签的计算（在DataLoader中完成）：
            # oracle_attn: 每个GOP的注意力权重（来自VLM）
            soft_labels = F.softmax(oracle_attn / 0.1, dim=0)
        """
        # 预测分布
        pred_dist = F.softmax(pred_scores / self.temperature, dim=0)   # (N,)

        # 目标分布（软标签）
        tgt_dist = F.softmax(soft_labels / self.temperature, dim=0)    # (N,)

        # 交叉熵：H(target, predicted) = -Σ target_i * log(predicted_i)
        # 注意：这不是分类的交叉熵，而是两个分布之间的交叉熵
        loss = -(tgt_dist * (pred_dist + 1e-10).log()).sum()
        return loss


# ════════════════════════════════════════════════════════════════════════════
# 5. Alignment Regularization — 对齐正则化（阶段3辅助）
# ════════════════════════════════════════════════════════════════════════════

class AlignmentRegularizer(nn.Module):
    """
    防止VideoAdaptationLayer在微调时偏离CLIP语义空间。

    【为什么需要这个？】
    阶段3训练时，网络B可能为了提升检索准确率，
    把GOP向量变形成一个"奇怪的"但对当前训练集有效的表示，
    失去了在新视频上的泛化能力（过拟合）。

    通过保持适配后的向量与CLIP visual embedding的余弦相似度，
    确保表示不会偏离CLIP语义空间太远。
    """

    def forward(self,
                v_adapted:     torch.Tensor,
                clip_v_targets: torch.Tensor) -> torch.Tensor:
        """
        v_adapted:      (B, 256) — 经过VideoAdaptationLayer的GOP向量
        clip_v_targets: (B, 512) — 对应的CLIP visual embedding（离线预计算，固定）

        返回: scalar — 正则化损失

        注意：v_adapted是256维，clip_v_targets是512维，
        实际使用时需要先把clip_v_targets投影到256维，
        或者把v_adapted投影到512维进行比较。
        这里用余弦相似度，维度不同时需要在外部处理投影。
        """
        # 1 - cosine_similarity：值越大说明偏离越多
        # 我们希望这个值尽量小（保持对齐）
        loss = 1.0 - F.cosine_similarity(
            v_adapted, clip_v_targets, dim=-1
        ).mean()
        return loss


# ════════════════════════════════════════════════════════════════════════════
# 6. 组合损失函数（阶段3总损失）
# ════════════════════════════════════════════════════════════════════════════

class RouterLoss(nn.Module):
    """
    路由网络训练的完整损失函数：

        L_total = L_BPR + w_listnet * L_ListNet + w_align * L_Align

    其中：
        L_BPR:     核心排序损失（每个epoch都用）
        L_ListNet: 列表级辅助损失（epoch > listnet_start_epoch 才用）
        L_Align:   对齐正则化（防止表示退化）

    权重通过 epoch 参数动态调整（课程学习）
    """

    def __init__(self,
                 w_listnet: float = 0.3,
                 w_align:   float = 0.1,
                 listnet_start_epoch: int = 26,
                 bpr_temperature: float = 0.1):
        super().__init__()
        self.bpr      = BPRLoss()
        self.listnet  = ListNetLoss()
        self.align_reg = AlignmentRegularizer()

        self.w_listnet = w_listnet
        self.w_align   = w_align
        self.listnet_start_epoch = listnet_start_epoch

    def forward(self,
                scores:          torch.Tensor,
                pos_mask:        torch.Tensor,
                neg_indices:     torch.Tensor,
                soft_labels:     Optional[torch.Tensor] = None,
                v_adapted:       Optional[torch.Tensor] = None,
                clip_v_targets:  Optional[torch.Tensor] = None,
                epoch:           int = 0) -> dict:
        """
        参数：
            scores:         (N,) — 所有GOP的预测分数
            pos_mask:       (N,) bool — 哪些GOP是正样本
            neg_indices:    (K,) int  — 负样本GOP的索引
            soft_labels:    (N,) — 软标签（可选，用于ListNet）
            v_adapted:      (N, 256) — 适配后的GOP向量（可选，用于对齐正则）
            clip_v_targets: (N, 256) — CLIP目标（可选，用于对齐正则）
            epoch:          当前epoch数（控制辅助损失是否启用）

        返回：
            dict: {"total": ..., "bpr": ..., "listnet": ..., "align": ...}

        使用示例：
            loss_dict = router_loss(
                scores=scores,
                pos_mask=pos_mask,
                neg_indices=neg_idx,
                soft_labels=soft_labels,
                epoch=current_epoch,
            )
            loss_dict["total"].backward()
        """
        loss_dict = {}

        # ── BPR主损失 ─────────────────────────────────────────────────────────
        pos_scores = scores[pos_mask]       # 正样本的分数
        neg_scores = scores[neg_indices]    # 负样本的分数
        l_bpr = self.bpr(pos_scores, neg_scores)
        loss_dict["bpr"] = l_bpr

        total_loss = l_bpr

        # ── ListNet辅助损失（到指定epoch才启用）──────────────────────────────
        if soft_labels is not None and epoch >= self.listnet_start_epoch:
            l_listnet = self.listnet(scores, soft_labels)
            loss_dict["listnet"] = l_listnet
            total_loss = total_loss + self.w_listnet * l_listnet
        else:
            loss_dict["listnet"] = torch.tensor(0.0)

        # ── 对齐正则化 ────────────────────────────────────────────────────────
        if v_adapted is not None and clip_v_targets is not None:
            # 注：这里需要v_adapted和clip_v_targets维度一致
            # 简化实现：直接用余弦相似度
            if v_adapted.size(-1) != clip_v_targets.size(-1):
                # 维度不同时跳过（完整实现需要投影层）
                loss_dict["align"] = torch.tensor(0.0)
            else:
                l_align = self.align_reg(v_adapted, clip_v_targets)
                loss_dict["align"] = l_align
                total_loss = total_loss + self.w_align * l_align
        else:
            loss_dict["align"] = torch.tensor(0.0)

        loss_dict["total"] = total_loss
        return loss_dict
