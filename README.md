# CD-QALE：压缩域查询自适应懒编码

**Compressed-Domain Query-Adaptive Lazy Encoding for Edge Video LLM Inference**

---

## 项目概述

CD-QALE 是一个针对端侧视频大模型推理的优化框架。

**核心思想**：现代视频大模型（VLM）的推理瓶颈在于对整段视频做全量解码和视觉编码，
而大部分视频帧与用户提问根本不相关。CD-QALE 从 H.264/H.265 码流中提取原本就存在的
"免费信号"（运动矢量和DC系数），在**不触发 GPU 解码**的前提下，
精准定位相关片段，只对这些片段做完整处理。

```
传统方案：解码全部帧(100%) → ViT全部帧(100%) → LLM处理
CD-QALE：码流解析(~8%) → 路由定位 → 解码相关帧(~15%) → ViT→LLM
```

---

## 快速上手

### 环境安装

```bash
# 克隆项目
git clone <your-repo>
cd cd_qale

# 安装依赖
pip install -r requirements.txt

# 验证安装
python -c "import torch; import clip; print('安装成功')"
```

### 项目结构

```
cd_qale/
├── config.py                    # ← 所有超参数（从这里开始读）
├── requirements.txt
│
├── data/
│   ├── bitstream_parser.py      # 从H.264/H.265码流提取MV和I帧特征
│   └── dataset.py               # PyTorch Dataset + Oracle标签生成
│
├── models/
│   ├── network_a.py             # 网络A：CDEncoder（压缩域 → 语义向量）
│   ├── network_b.py             # 网络B：CDQALERouter（语义向量 + Query → 分数）
│   └── losses.py                # InfoNCE / BPR / ListNet 损失函数
│
├── train/
│   ├── pretrain_encoder.py      # 阶段1+2：无监督预训练网络A
│   └── train_router.py          # 阶段3：有监督训练网络B
│
├── inference/
│   └── pipeline.py              # 完整推理流水线（端到端接口）
│
└── evaluate.py                  # 评估脚本（Recall@K, NDCG, 延迟等）
```

---

## 数据准备

### Step 1：提取视频特征（一次性，存为缓存）

```python
from data.bitstream_parser import extract_video_features, save_gop_features

# 对每个视频提取GOP特征
gop_features = extract_video_features(
    video_path="videos/my_video.mp4",
    verbose=True  # 显示进度
)

# 保存为HDF5缓存（之后训练直接从缓存读取）
save_gop_features(gop_features, "data/features/my_video.h5")

print(f"视频共 {len(gop_features)} 个GOP")
# 输出示例：视频共 120 个GOP（2分钟视频，每GOP约1秒）

# 查看第一个GOP的特征
first_gop = gop_features[0]
print(f"GOP 0: {first_gop['start_sec']:.1f}s - {first_gop['end_sec']:.1f}s")
print(f"DC缩略图: {first_gop['dc_thumbnail'].shape}")  # (3, 18, 32)
print(f"MV统计: {first_gop['mv_stats'].shape}")         # (21,)
print(f"MV场图: {first_gop['mv_field'].shape}")          # (2, 16, 9)
```

### Step 2：生成Oracle标签（需要GPU和VLM）

Oracle标签是网络B的训练目标：给每个(视频, 问题)对标注"哪些GOP包含答案"。

```python
from data.dataset import generate_oracle_labels

# 准备视频列表（每个视频配若干问题）
video_list = [
    {
        "video_id":   "v001",
        "video_path": "videos/v001.mp4",
        "queries": [
            "这个人什么时候摔倒的？",
            "视频中出现了几辆车？",
            "背景音乐在什么时候开始？",
        ],
        "gop_list": gop_features,  # 来自Step 1
    },
    # ... 更多视频
]

# 生成Oracle标签（需要约8-12小时处理100K视频，小规模实验几分钟）
generate_oracle_labels(video_list, "data/oracle_labels.json")
```

---

## 训练流程

### 阶段1+2：预训练网络A（无监督，不需要标注数据）

```bash
# 自动完成：
# - 预计算CLIP目标特征（约8小时，100K视频）
# - 阶段1：视觉-CLIP对齐（InfoNCE loss）
# - 阶段2：运动-语义变化对齐
python train/pretrain_encoder.py
```

### 阶段3：训练路由网络B（有监督）

```bash
# 需要先完成阶段1+2，并生成Oracle标签
python train/train_router.py
```

训练过程会自动实现课程学习（Curriculum Learning）：
- Epoch 1-5：只用简单负样本
- Epoch 6-15：加入困难负样本（视觉相似但时序不对）
- Epoch 16-25：加入时序相邻负样本
- Epoch 21-30：解冻网络A后两层联合微调

---

## 推理

### 单次推理

```python
from inference.pipeline import CDQALEPipeline

# 初始化（加载模型，只需一次）
pipeline = CDQALEPipeline(
    checkpoint_path="checkpoints/router_best.pt",
    device="cpu",             # 边缘设备推荐使用CPU
    use_feature_cache=True,   # 缓存GOP特征（同一视频多次提问时）
)

# 推理
result = pipeline.route(
    video_path="videos/test.mp4",
    query="视频中那个人什么时候摔倒的？",
    top_k=10,
)

print(result.summary())
# 输出示例：
# Query:  视频中那个人什么时候摔倒的？
# 视频共 120 个GOP，选出 10 个（解码比例: 8.3%）
# 选中的片段:
#   GOP#34: 34.0s-35.0s (score=0.912)
#   GOP#35: 35.0s-36.0s (score=0.887)
#   ...
# 耗时: 解析=45.2ms  编码=12.3ms  路由=0.8ms  总计=58.3ms
```

### 多轮对话（同一视频多个问题）

```python
# 第一次调用：解析+编码（一次性开销）
# 后续调用：只有路由打分（<1ms）
queries = [
    "这个人什么时候摔倒的？",
    "摔倒之前他在做什么？",
    "视频里一共有几个人？",
]

results = pipeline.route_batch("video.mp4", queries, top_k=8)
for result in results:
    print(f"[{result.query}] → {result.t_total_ms:.1f}ms")
# 输出：
# [第1个问题] → 58.3ms（包含解析+编码）
# [第2个问题] → 0.9ms（缓存命中，只做路由）
# [第3个问题] → 0.8ms（缓存命中）
```

### 命令行推理

```bash
python inference/pipeline.py \
    --video videos/test.mp4 \
    --query "第一辆车是什么颜色？" \
    --topk 8 \
    --checkpoint checkpoints/router_best.pt \
    --output results/output.json
```

---

## 评估

```bash
# 评估路由质量（Recall@K%, NDCG@K%）
python evaluate.py \
    --mode routing \
    --checkpoint checkpoints/router_best.pt \
    --oracle data/oracle_labels.json

# 推理延迟基准测试
python evaluate.py \
    --mode efficiency \
    --checkpoint checkpoints/router_best.pt \
    --test_video videos/test_1min.mp4

# 完整评估
python evaluate.py --mode all
```

预期结果（在 Video-MME 验证集上）：

| 指标 | @10% | @20% | @30% |
|------|------|------|------|
| Recall | ~0.58 | ~0.72 | ~0.83 |
| Precision | ~0.52 | ~0.48 | ~0.42 |
| NDCG | ~0.61 | ~0.74 | ~0.82 |

---

## 超参数修改指南

所有超参数集中在 `config.py`，常见修改场景：

```python
# config.py

# 1. 调整视频处理粒度（修改DC图分辨率）
dc_img_width  = 32   # ← 调大→更多语义，但更慢
dc_img_height = 18

# 2. 调整批大小（显存不足时调小）
pretrain_batch_size = 256  # ← 调小至64或128

# 3. 调整Top-K（更多片段 → 更高准确率，但解码更多）
top_k = 10   # ← 推荐 5-20 之间

# 4. 切换到CPU推理（边缘设备）
device = "cpu"   # ← 从"cuda"改为"cpu"
```

---

## 常见问题

**Q: 为什么需要两个网络？不能合二为一吗？**

A: 网络A（CDEncoder）处理的是视频侧信息，与query无关，可以离线预计算并缓存。
网络B（Router）做跨模态匹配，必须在query到来时才运行。
分离设计使得同一视频多次提问时，网络A的计算只需一次，大幅降低多轮对话延迟。

**Q: 支持哪些视频格式？**

A: 目前支持 H.264（.mp4, .mkv）和 H.265（.mp4, .hevc）。
AV1 格式的 MV 结构更复杂，暂不支持，会自动退化到使用I帧缩略图。

**Q: 在没有GPU的机器上能用吗？**

A: 可以。推理阶段（inference/pipeline.py）可以完全在CPU上运行，
适合边缘设备（树莓派、移动端等）。训练阶段建议使用GPU。

**Q: 需要多少训练数据？**

A: 阶段1+2（预训练）不需要任何标注数据，100K+视频最佳，但5K视频也能跑通。
阶段3（路由训练）需要5K-10K个(视频,问题)对的Oracle标签，生成约需8-12小时GPU。

---

## 参考文献

本项目结合了以下工作的思路：

- **AKS**（CVPR 2025）：自适应关键帧采样
- **EarlyTom**（CVPR 2026）：Encoder内部早期压缩
- **ReKV**（ICLR 2025）：流式KV Cache检索
- **CLIP**（ICML 2021）：跨模态视觉-语言预训练
- **BPR**（UAI 2009）：贝叶斯个性化排序
