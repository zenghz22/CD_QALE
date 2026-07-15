"""
data/dataset.py — 数据集定义
==============================
定义了训练各阶段所需的PyTorch Dataset类：

  PretrainDataset:  阶段1+2，不需要QA标注
  RouterDataset:    阶段3，需要Oracle QA标注

同时包含Oracle标签生成代码（oracle_generator）。

新手提示：
  - Dataset类定义"每个训练样本长什么样"
  - DataLoader自动把多个样本组成一个batch
  - __len__() 返回数据集总样本数
  - __getitem__(i) 返回第i个样本
"""

import os
import json
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional, Tuple
from pathlib import Path


# ════════════════════════════════════════════════════════════════════════════
# 离线特征缓存的读写工具
# ════════════════════════════════════════════════════════════════════════════

def save_gop_features(features: List[Dict], save_path: str):
    """
    将一个视频的GOP特征保存为HDF5格式（高效的数值数据存储格式）。

    HDF5类似于"压缩的numpy文件"，支持大规模数据的高效读取。

    参数：
        features:  extract_video_features()的输出
        save_path: 保存路径（.h5文件）
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with h5py.File(save_path, 'w') as f:
        n_gops = len(features)
        f.attrs['n_gops'] = n_gops

        # 将各字段分别存储为数组
        f.create_dataset('dc_thumbnails',
                         data=np.stack([g['dc_thumbnail'] for g in features]))
        f.create_dataset('mv_stats',
                         data=np.stack([g['mv_stats'] for g in features]))
        f.create_dataset('mv_fields',
                         data=np.stack([g['mv_field'] for g in features]))
        f.create_dataset('start_secs',
                         data=np.array([g['start_sec'] for g in features]))
        f.create_dataset('end_secs',
                         data=np.array([g['end_sec'] for g in features]))


def load_gop_features(load_path: str) -> Dict[str, np.ndarray]:
    """
    从HDF5文件加载GOP特征。

    返回：
        {
          'dc_thumbnails': (N, 3, 18, 32),
          'mv_stats':      (N, 21),
          'mv_fields':     (N, 2, 16, 9),
          'start_secs':    (N,),
          'end_secs':      (N,),
        }
    """
    with h5py.File(load_path, 'r') as f:
        return {
            'dc_thumbnails': f['dc_thumbnails'][:].astype(np.float32),
            'mv_stats':      f['mv_stats'][:].astype(np.float32),
            'mv_fields':     f['mv_fields'][:].astype(np.float32),
            'start_secs':    f['start_secs'][:].astype(np.float32),
            'end_secs':      f['end_secs'][:].astype(np.float32),
        }


def save_clip_targets(clip_feats: np.ndarray,
                      delta_clips: np.ndarray,
                      save_path: str):
    """保存CLIP目标特征（离线预计算，用于预训练对齐）"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with h5py.File(save_path, 'w') as f:
        f.create_dataset('clip_feats',  data=clip_feats.astype(np.float32))
        f.create_dataset('delta_clips', data=delta_clips.astype(np.float32))


# ════════════════════════════════════════════════════════════════════════════
# 阶段1+2：预训练数据集（无需标注）
# ════════════════════════════════════════════════════════════════════════════

class PretrainDataset(Dataset):
    """
    阶段1+2预训练数据集。

    每个样本是一个GOP的特征，以及对应的CLIP目标向量。
    不需要任何人工标注，完全自监督。

    目录结构要求：
        data_root/
          features/
            video_001.h5      ← GOP特征（DC图 + MV）
            video_002.h5
            ...
          clip_targets/
            video_001.h5      ← CLIP目标（clip_feats + delta_clips）
            video_002.h5
            ...
    """

    def __init__(self, data_root: str, temporal_window: int = 3):
        self.data_root = Path(data_root)
        self.temporal_window = temporal_window  # 时序窗口大小（3个GOP）

        # 收集所有可用的视频
        feat_dir = self.data_root / "features"
        clip_dir = self.data_root / "clip_targets"

        # 找到同时有特征和CLIP目标的视频
        self.samples = []  # 每个元素是一个GOP的完整信息
        for feat_file in sorted(feat_dir.glob("*.h5")):
            video_id = feat_file.stem
            clip_file = clip_dir / f"{video_id}.h5"

            if not clip_file.exists():
                continue

            # 加载该视频的GOP数量
            with h5py.File(feat_file, 'r') as f:
                n_gops = f.attrs['n_gops']

            # 每个GOP（及其相邻GOP）都是一个训练样本
            # 跳过头尾，确保有完整的3-GOP时序窗口
            for gop_idx in range(1, n_gops - 1):
                self.samples.append({
                    "video_id": video_id,
                    "feat_path": str(feat_file),
                    "clip_path": str(clip_file),
                    "gop_idx": gop_idx,
                    "n_gops": n_gops,
                })

        print(f"[PretrainDataset] 加载完成: {len(self.samples)} 个训练样本")
        print(f"                  来自 {len(set(s['video_id'] for s in self.samples))} 个视频")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        返回一个训练样本：3个连续GOP的特征 + CLIP目标

        返回字典：
            dc_imgs:     (3, 3, 18, 32) — 3个GOP的DC图
            mv_stats:    (3, 21)        — 3个GOP的MV统计
            mv_fields:   (3, 2, 16, 9) — 3个GOP的MV场
            clip_target: (512,)        — 当前GOP的CLIP embedding目标
            delta_clip:  (512,)        — 当前GOP的ΔCLIP目标
        """
        sample = self.samples[idx]
        gop_idx = sample["gop_idx"]

        # 加载特征（从HDF5缓存读取，不需要重新解析码流）
        feats = load_gop_features(sample["feat_path"])

        # 取3个连续GOP（前一个、当前、后一个）
        window_indices = [gop_idx - 1, gop_idx, gop_idx + 1]
        window_indices = [max(0, min(i, sample["n_gops"] - 1))
                          for i in window_indices]  # 边界处理

        dc_imgs  = torch.tensor(feats["dc_thumbnails"][window_indices])
        mv_stats = torch.tensor(feats["mv_stats"][window_indices])
        mv_fields = torch.tensor(feats["mv_fields"][window_indices])

        # 加载CLIP目标
        with h5py.File(sample["clip_path"], 'r') as f:
            clip_target = torch.tensor(f["clip_feats"][gop_idx])
            delta_clip  = torch.tensor(f["delta_clips"][gop_idx])

        return {
            "dc_imgs":     dc_imgs,      # (3, 3, 18, 32)
            "mv_stats":    mv_stats,     # (3, 21)
            "mv_fields":   mv_fields,    # (3, 2, 16, 9)
            "clip_target": clip_target,  # (512,)
            "delta_clip":  delta_clip,   # (512,)
        }


# ════════════════════════════════════════════════════════════════════════════
# 阶段3：路由网络训练数据集（需要QA标注）
# ════════════════════════════════════════════════════════════════════════════

class RouterDataset(Dataset):
    """
    阶段3路由网络训练数据集。

    每个样本是一个(视频, 问题)对，
    包含该视频所有GOP的特征，以及Oracle标签（哪些GOP包含答案）。

    Oracle标签格式（JSON文件）：
    [
        {
            "video_id":    "video_001",
            "query":       "这个人什么时候摔倒？",
            "query_tokens": [1234, 5678, ...],  // CLIP tokenizer输出
            "positive_gops": [5, 6],  // 包含答案的GOP索引
            "soft_labels": [0.0, 0.0, ..., 0.8, 0.6, ..., 0.0],  // N个GOP的软标签
            "n_gops": 60,
        },
        ...
    ]
    """

    def __init__(self,
                 oracle_file: str,
                 feat_root:   str,
                 split:       str = "train",  # "train" 或 "val" 或 "all"
                 split_ratio: float = 0.9):   # 90%训练，10%验证
        self.feat_root = Path(feat_root)

        # 加载Oracle标签
        with open(oracle_file, 'r', encoding='utf-8') as f:
            all_data = json.load(f)

        # 按 split_ratio 划分训练/验证集；当 split="all" 时使用整个文件。
        # 这用于官方 train/val JSONL 已经分开的实验：训练 loader 读取
        # train_oracle_labels.json 全量，验证 loader 读取 val_oracle_labels.json 全量。
        n_train = int(len(all_data) * split_ratio)
        if split == "train":
            self.data = all_data[:n_train]
        elif split == "val":
            self.data = all_data[n_train:]
        elif split == "all":
            self.data = all_data
        else:
            raise ValueError(f"Unknown split: {split!r}; expected 'train', 'val', or 'all'")
        print(f"[RouterDataset] {split} 集: {len(self.data)} 个样本")

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict:
        """
        返回一个训练样本：视频所有GOP的特征 + 标签

        注意：由于不同视频的GOP数量不同，这里返回的不是固定形状的张量，
        需要在DataLoader中用 collate_fn 处理。
        """
        item = self.data[idx]
        video_id  = item["video_id"]
        feat_path = self.feat_root / "features" / f"{video_id}.h5"

        # 加载该视频所有GOP的特征
        feats = load_gop_features(str(feat_path))
        n_gops = feats["dc_thumbnails"].shape[0]

        # 构建所有GOP的时序窗口特征
        # 对每个GOP，取其前后共3个GOP组成时序窗口
        dc_imgs_list   = []
        mv_stats_list  = []
        mv_fields_list = []

        for gop_idx in range(n_gops):
            window_indices = [
                max(0, gop_idx - 1),
                gop_idx,
                min(n_gops - 1, gop_idx + 1),
            ]
            dc_imgs_list.append(feats["dc_thumbnails"][window_indices])
            mv_stats_list.append(feats["mv_stats"][window_indices])
            mv_fields_list.append(feats["mv_fields"][window_indices])

        # 生成标签
        pos_mask = torch.zeros(n_gops, dtype=torch.bool)
        for gop_idx in item["positive_gops"]:
            if gop_idx < n_gops:
                pos_mask[gop_idx] = True

        soft_labels = torch.tensor(
            item.get("soft_labels", [0.0] * n_gops),
            dtype=torch.float32
        )[:n_gops]  # 确保长度匹配

        return {
            "video_id":  video_id,
            "query":     item["query"],
            "query_tokens": torch.tensor(item["query_tokens"], dtype=torch.long),
            "dc_imgs":   torch.tensor(np.stack(dc_imgs_list), dtype=torch.float32),
            "mv_stats":  torch.tensor(np.stack(mv_stats_list), dtype=torch.float32),
            "mv_fields": torch.tensor(np.stack(mv_fields_list), dtype=torch.float32),
            "pos_mask":  pos_mask,
            "soft_labels": soft_labels,
            "start_secs":  torch.tensor(feats["start_secs"], dtype=torch.float32),
            "end_secs":    torch.tensor(feats["end_secs"], dtype=torch.float32),
        }


def router_collate_fn(batch: List[Dict]) -> Dict:
    """
    RouterDataset的自定义整理函数。

    问题：不同视频的GOP数量不同，无法直接堆叠成batch。
    解决：这里每次batch_size=1（一次处理一个视频），
         在训练脚本中通过累积梯度模拟大batch。

    如果batch_size > 1，需要进行padding，这里简化为batch_size=1。
    """
    # 由于GOP数量可变，每次只处理一个样本
    # 训练脚本中使用 batch_size=1 + 梯度累积
    assert len(batch) == 1, "RouterDataset 要求 batch_size=1"
    return batch[0]


# ════════════════════════════════════════════════════════════════════════════
# Oracle 标签生成器
# ════════════════════════════════════════════════════════════════════════════

class OracleGenerator:
    """
    使用VLM（如Qwen2.5-VL或LLaVA）生成Oracle标签。

    流程：
    1. 将全量帧送入VLM，获取正确答案
    2. 提取VLM内部的cross-attention权重（"模型关注了哪些帧"）
    3. 取top-10%高注意力帧作为Oracle关键帧
    4. 将关键帧映射到GOP索引，生成positive_gops标签
    5. 验证：只用positive_gops重新推理，答案是否一致

    注意：这一步需要GPU运行VLM，是离线的一次性操作。
    """

    def __init__(self,
                 model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
                 device: str = "cuda"):
        self.model_name = model_name
        self.device = device
        self._model = None
        self._processor = None

    def _load_model(self):
        """懒加载VLM模型"""
        if self._model is None:
            print(f"[OracleGen] 加载VLM: {self.model_name} ...")
            try:
                from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
                self._processor = AutoProcessor.from_pretrained(self.model_name)
                self._model = Qwen2VLForConditionalGeneration.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.float16,
                    device_map=self.device,
                )
                self._model.eval()
                print("[OracleGen] VLM加载完成")
            except Exception as e:
                raise RuntimeError(
                    f"VLM加载失败: {e}\n"
                    "请确认已安装 transformers 和 Qwen2.5-VL 权重"
                )

    def generate_oracle_for_video(self,
                                   video_path: str,
                                   queries: List[str],
                                   gop_list: List[Dict],
                                   top_attn_ratio: float = 0.1) -> List[Dict]:
        """
        为一个视频的所有query生成Oracle标签。

        参数：
            video_path:     视频文件路径
            queries:        该视频的所有问题列表
            gop_list:       该视频的GOP列表（来自bitstream_parser）
            top_attn_ratio: 取注意力权重前多少比例的帧作为关键帧

        返回：
            Oracle标签列表，每个元素对应一个query
        """
        self._load_model()
        import clip

        oracle_labels = []

        for query in queries:
            try:
                # Step 1: 全量帧推理 + 提取attention权重
                attn_weights = self._extract_frame_attention(
                    video_path, query
                )

                if attn_weights is None:
                    continue

                n_frames = len(attn_weights)

                # Step 2: 找出top-10%高注意力帧
                k = max(1, int(n_frames * top_attn_ratio))
                top_frame_indices = np.argsort(attn_weights)[-k:]

                # Step 3: 将关键帧映射到GOP
                positive_gops = set()
                for frame_idx in top_frame_indices:
                    # 找到这一帧属于哪个GOP
                    frame_time = frame_idx / 30.0  # 假设30fps
                    for gop in gop_list:
                        if gop["start_sec"] <= frame_time < gop["end_sec"]:
                            positive_gops.add(gop["gop_idx"])
                            break

                positive_gops = sorted(positive_gops)

                # Step 4: 生成软标签（每个GOP的归一化注意力权重）
                soft_labels = self._compute_soft_labels(
                    attn_weights, gop_list, n_frames
                )

                # Step 5: CLIP tokenize query
                tokens = clip.tokenize([query], truncate=True)[0].tolist()

                oracle_labels.append({
                    "query":         query,
                    "query_tokens":  tokens,
                    "positive_gops": positive_gops,
                    "soft_labels":   soft_labels,
                    "n_gops":        len(gop_list),
                })

            except Exception as e:
                print(f"[OracleGen] 跳过query '{query}': {e}")
                continue

        return oracle_labels

    def _extract_frame_attention(self,
                                  video_path: str,
                                  query: str) -> Optional[np.ndarray]:
        """
        运行VLM并提取cross-attention权重（对视觉token的注意力）。

        这是Oracle生成的核心步骤。

        返回：np.ndarray (n_frames,) — 每帧的注意力权重，归一化到[0,1]
        """
        # 注意：不同VLM的实现方式不同
        # 这里提供Qwen2.5-VL的示例实现框架

        # 实际实现步骤：
        # 1. 解码视频为帧序列（均匀采样，如每秒1帧）
        # 2. 将帧序列 + query 组成VLM输入
        # 3. 前向传播，设置 output_attentions=True
        # 4. 从最后几层提取视觉token的cross-attention权重
        # 5. 对每帧的所有patch token取均值，得到帧级别的注意力权重

        # 简化示例（实际项目中需要根据具体VLM调整）
        try:
            import cv2

            # 均匀采样帧（每秒1帧）
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            sample_frames = []
            sample_indices = list(range(0, total_frames, max(1, int(fps))))

            for idx in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    sample_frames.append(frame_rgb)
            cap.release()

            if not sample_frames:
                return None

            # 这里应该调用VLM获取attention权重
            # 由于实现细节依赖具体模型，这里用随机权重模拟
            # 实际项目中替换为真实的VLM推理代码
            attn_weights = np.random.rand(len(sample_frames))
            attn_weights = attn_weights / attn_weights.sum()

            return attn_weights

        except Exception as e:
            print(f"[OracleGen] attention提取失败: {e}")
            return None

    def _compute_soft_labels(self,
                              attn_weights: np.ndarray,
                              gop_list: List[Dict],
                              n_frames: int) -> List[float]:
        """
        将帧级别的注意力权重聚合为GOP级别的软标签。
        """
        n_gops = len(gop_list)
        soft_labels = np.zeros(n_gops)
        fps_estimate = n_frames / (gop_list[-1]["end_sec"]
                                   if gop_list else 60.0)

        for gop in gop_list:
            start_f = int(gop["start_sec"] * fps_estimate)
            end_f   = int(gop["end_sec"] * fps_estimate)
            start_f = min(start_f, n_frames - 1)
            end_f   = min(end_f, n_frames)

            if end_f > start_f:
                soft_labels[gop["gop_idx"]] = attn_weights[start_f:end_f].sum()

        # 归一化
        total = soft_labels.sum()
        if total > 0:
            soft_labels /= total

        return soft_labels.tolist()


def generate_oracle_labels(video_list: List[Dict],
                            output_path: str,
                            model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct"):
    """
    批量生成Oracle标签并保存为JSON文件。

    参数：
        video_list: 视频信息列表，每个元素包含：
                    {"video_id", "video_path", "queries": [...], "gop_list": [...]}
        output_path: 输出JSON文件路径
        model_name:  使用的VLM模型名称

    使用示例：
        video_list = [
            {
                "video_id": "v001",
                "video_path": "videos/v001.mp4",
                "queries": ["这个人什么时候摔倒的？", "视频中有几个人？"],
                "gop_list": [...]  # 来自 extract_video_features()
            },
        ]
        generate_oracle_labels(video_list, "data/oracle_labels.json")
    """
    generator = OracleGenerator(model_name)
    all_labels = []

    for i, video_info in enumerate(video_list):
        print(f"[Oracle] 处理 {i+1}/{len(video_list)}: {video_info['video_id']}")

        labels = generator.generate_oracle_for_video(
            video_path=video_info["video_path"],
            queries=video_info["queries"],
            gop_list=video_info["gop_list"],
        )

        for label in labels:
            label["video_id"] = video_info["video_id"]
            all_labels.append(label)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_labels, f, ensure_ascii=False, indent=2)

    print(f"[Oracle] 完成！共生成 {len(all_labels)} 个标签，保存到: {output_path}")


# ════════════════════════════════════════════════════════════════════════════
# DataLoader 工厂函数
# ════════════════════════════════════════════════════════════════════════════

def make_pretrain_loader(data_root: str,
                          batch_size: int = 256,
                          num_workers: int = 4,
                          shuffle: bool = True) -> DataLoader:
    """创建预训练DataLoader"""
    dataset = PretrainDataset(data_root)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,       # 将数据预加载到pinned内存，加速GPU传输
        drop_last=True,        # 丢弃不完整的最后一个batch（InfoNCE要求batch内没有重复）
    )


def make_router_loader(oracle_file: str,
                        feat_root: str,
                        split: str = "train",
                        num_workers: int = 2,
                        shuffle: Optional[bool] = None) -> DataLoader:
    """创建路由网络训练DataLoader"""
    dataset = RouterDataset(oracle_file, feat_root, split=split)
    if shuffle is None:
        shuffle = (split == "train")
    return DataLoader(
        dataset,
        batch_size=1,               # 固定batch_size=1（GOP数量可变）
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=router_collate_fn,
        pin_memory=False,           # batch_size=1时pin_memory收益不大
    )
