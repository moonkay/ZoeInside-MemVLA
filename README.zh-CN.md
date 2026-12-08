# ZoeInside-MemVLA

## 概述

**ZoeInside-MemVLA** 基于 [SimpleMemVLA](https://github.com/OpenBMB/SimpleMemVLA) 构建，结合训练期视觉注意力与困难样本重采样进行动作学习。模型沿用VLM与DiT动作头架构：VLM理解历史观测、当前场景和任务指令，动作头结合子任务条件与机器人状态生成动作，并在RoboMME的16项操作任务上进行评估。

训练时增加门控视觉Cross-Attention，使动作头直接查询VLM已经计算出的当前腕部图像特征。部署时移除新增分支，保留训练后的VLM与原有动作头参数，历史观测、腕部图像和子任务条件通路继续保留。

微调同时采用困难样本与关键阶段感知的静态重采样，在保留全部原始有效执行Anchor的基础上，提高困难Episode、关键操作阶段和验证表现较低任务的训练曝光量。

| 最高成功率 | 最高三次评测平均成功率 |
|:---:|:---:|
| **89.250%**，714/800 | **89.167%**，seed 104、0、1 |

![训练期视觉辅助与部署架构](assets/perception_architecture.svg)

紫色虚线表示仅训练时启用的视觉分支。推理的10次更新反复调用同一个DiT，不是10次机器人执行。

## 方法

### 1. 从历史与子任务构建动作条件

VLM融合视觉历史、当前观测与任务指令。子任务隐藏特征及其词嵌入分别从2560维投影到2048维后融合，与一个机器人状态Token和30个动作Token共同进入DiT。历史信息通过VLM和子任务条件传递；本次不增加独立记忆模块。

### 2. 训练时增加门控视觉注意力

从VLM输出中提取当前腕部图像位置的隐藏特征，投影为2048维，作为Cross-Attention的Key和Value；动作头当前的条件、状态、动作整条序列作为Query。

模块插在零基索引`[3,7,11,15]`之后，即第4、8、12、16个DiT Block之后。每处使用Query LayerNorm、16头Cross-Attention和独立零初始化标量门控，通过`tanh(gate)`控制残差融合。

### 3. 共同微调、部署移除

Backbone和动作头均全参数微调，损失保持Flow Matching与子任务文本损失之和，两项系数为1。推理移除新增分支，从一次高斯噪声开始进行10次速度场更新，输出30步动作预测。部署模型唯一推理参数量为**5,708,513,800**，共享权重只计一次。

### 4. 困难样本与关键阶段重采样

在原始数据中，优先选择困难Episode对应的样本、子任务标签以`insert`、`press`、`put`、`place`或`release`开头的操作阶段，以及记录的验证成功率低于90%的任务样本。

全部原始有效执行Anchor至少保留一次，再选择13,246个重点Anchor，每个追加10～24份，共增加158,952条训练索引，约为原始有效Anchor数量的三分之一。重点Anchor的选择概率和额外复制数分配使用已记录的验证结果。

该方法通过冻结索引重复抽取原有数据，不新增采集Episode，也不是训练过程中在线调整概率的动态采样。具体构造见[采样代码](scripts/prepare_static_resampling.py)、[重点样本记录](data/resampling/selection.csv)和[各任务分布](release/results/data_distribution.json)。

## 实验结果

采用原始RoboMME test，16任务、每任务50次、每轮800次；所有任务共用同一checkpoint，改变模型seed，环境Episode种子保持固定。以下均为推理关闭Perception的配置。

| 最佳模型种子 | 成功次数 | 成功率 |
|---|---:|---:|
| **104** | **714/800** | **89.250%** |
| **0** | **713/800** | **89.125%** |
| **1** | **713/800** | **89.125%** |
| **平均** | **2140/2400** | **89.167%** |

### 16任务成功率明细

| 任务 | Seed 104 | Seed 0 | Seed 1 | 平均成功率 |
| :--- | ---: | ---: | ---: | ---: |
| BinFill | 39/50 | 37/50 | 40/50 | 77.333% |
| PickXtimes | 50/50 | 50/50 | 50/50 | 100.000% |
| SwingXtimes | 50/50 | 48/50 | 49/50 | 98.000% |
| StopCube | 45/50 | 45/50 | 46/50 | 90.667% |
| VideoUnmask | 50/50 | 50/50 | 50/50 | 100.000% |
| ButtonUnmask | 48/50 | 49/50 | 48/50 | 96.667% |
| VideoUnmaskSwap | 45/50 | 46/50 | 46/50 | 91.333% |
| ButtonUnmaskSwap | 45/50 | 46/50 | 46/50 | 91.333% |
| PickHighlight | 46/50 | 47/50 | 45/50 | 92.000% |
| VideoRepick | 35/50 | 36/50 | 33/50 | 69.333% |
| VideoPlaceButton | 42/50 | 42/50 | 42/50 | 84.000% |
| VideoPlaceOrder | 45/50 | 45/50 | 44/50 | 89.333% |
| MoveCube | 48/50 | 47/50 | 49/50 | 96.000% |
| InsertPeg | 27/50 | 26/50 | 27/50 | 53.333% |
| PatternLock | 50/50 | 50/50 | 49/50 | 99.333% |
| RouteStick | 49/50 | 49/50 | 49/50 | 98.000% |
| **总体** | **714/800** | **713/800** | **713/800** | **89.167%** |

## 模型权重

| 模型 | 下载链接 |
| --- | --- |
| ZoeInside-MemVLA | [Hugging Face](https://huggingface.co/yuesun06/ZoeInside-MemVLA) / [ModelScope](https://www.modelscope.ai/models/yuesun/ZoeInside-MemVLA) |

## 安装

运行环境为Linux/CUDA，Python 3.10.22。

在仓库根目录安装：

```bash
python -m pip install -r requirements.txt -c requirements/perception-constraints.txt
python -m pip install -e . --no-deps
```

## 训练

训练基于原始RoboMME数据，采用困难样本与关键阶段感知的静态重采样，提高困难样本、重要操作阶段及验证表现较低任务的训练占比，同时保留所有任务参与训练。在此基础上，启用Perception Attention，对VLM与动作头进行联合全参数微调。

| 参数 | 配置 |
|---|---|
| GPU | 4张H200 |
| 每卡batch size / 梯度积累 | 4 / 1 |
| Backbone / Action Head及分支学习率 | 1e-6 / 1e-5 |
| 优化器 | AdamW，betas 0.9/0.95，epsilon 1e-8 |
| 学习率调度 | warmup与cosine衰减，具体运行配置见训练快照 |
| 精度 / 分片 | BF16、训练TF32、ZeRO-2 |
| 历史模式 / 训练seed | `variable_history=false` / 429 |

完整初始化和优化器运行历史保存在训练快照中。使用冻结采样索引的训练入口如下：

```bash
INIT_CHECKPOINT=/absolute/path/to/initialization_checkpoint \
ROOT_DIR=/absolute/path/to/original_robomme_lerobot \
OUTPUT_DIR=/absolute/path/to/new_training_output \
  bash scripts/train_perception.sh
```

## 推理与测评

在已准备环境中，使用导出的无分支权重：

```bash
CHECKPOINT=/absolute/path/to/exported_branch_free_checkpoint \
GPUS=4,5,6,7 NUM_GPUS=4 GROUP_SIZE=10 \
DATASET_SPLIT=test EPISODES_PER_TASK=50 \
RUN_DIR=/absolute/path/to/new_results \
  bash scripts/eval_robomme.sh
```

## 致谢

本项目基于 [SimpleMemVLA](https://github.com/OpenBMB/SimpleMemVLA) 构建。我们感谢其作者和贡献者公开预训练模型检查点与代码，也感谢RoboMME和ManiSkill团队提供基准测试与仿真基础设施。上游归属与许可通知均予以保留，参见[许可证](LICENSE)。
