# PJ3 图像分类

复旦大学 CS60009.01 智能信息处理的统计方法 · 组 14-1 · 组长张海容 · 6 人组。截止 **2026-12-23 23:59（北京时间）**，由一位组员在 e-learning 提交。

指导文档（2026-12-03）要求沿用 PJ2 的 Food-101 六类和 Imagenette，比较端到端深度网络与全局、局部特征。项目同时保留转述的 e-learning 要求，在 Fashion-MNIST 与 Food-101 六类上统一比较像素线性、特征浅层、CNN、Transformer 四类方法。Food-101 目前沿用指导文档的六类子集，两条实验线共用该结果。指导文档另列 12 月 24 日课堂汇报，并举例使用 `Project3-组号.docx`；转述为仅交报告与代码，命名 `学号_姓名_PJ3.zip`，包含 PDF、源代码、训练日志和结果表。启动阶段只准备报告与代码，两种报告格式均可生成，提交与汇报口径由组长核对。

## 目录结构

```text
data/raw/                    # 本地数据（不入库）
data/manifest.json           # A 生成的统一数据清单（不入库）
src/data_prep.py             # 划分及检查
src/evaluate.py              # 预测 → 指标、混淆矩阵与错误清单
experiments/                 # B–E 的实验入口，已有合成数据占位入口
outputs/                     # 各包运行产物、A 的数据统计、组长的对比表
report/                      # 报告 Markdown，按章节成稿
scripts/                     # 备数据、冒烟、自检、生成报告和分工 DOCX
tests/test_contract.py        # 文件接口契约
docs/分工说明.md              # 认领与验收
docs/分工说明.docx            # 可发给同学的版本
```

## 数据与划分

| 标识 | 数据集 | 类别数 | 训练 | 验证 | 测试 | 训练/验证/测试占比 |
|---|---|---:|---:|---:|---:|---|
| `food101` | Food-101 课程六类 | 6 | 4050 | 450 | 1500 | 67.50% / 7.50% / 25.00% |
| `imagenette` | Imagenette 320 | 10 | 8525 | 944 | 3925 | 63.65% / 7.05% / 29.30% |
| `fashion_mnist` | Fashion-MNIST | 10 | 54000 | 6000 | 10000 | 77.14% / 8.57% / 14.29% |

PJ2 两套数据保留其原始测试集合与顺序，Fashion-MNIST 保留官方测试集。按 `classes` 顺序逐类处理官方训练集，先按相对路径升序，再用同一个 `random.Random(42)` 逐类洗牌，取前 `max(1, n // 10)` 张作验证；训练和验证分别按路径排序。Fashion-MNIST 官方测试集由导出目录按类顺序、类内按原始索引文件名排序。划分与训练主种子均为 **42**，正式训练还应固定各框架及 DataLoader 随机源，记录额外随机种子和确定性设置。各组使用 A 公布的同一清单 SHA-256。

现有 PJ2 数据可在 PJ3 中建相对软链接，也可以复制两个已解压目录。命令从 PJ3 根目录执行一次。

```bash
mkdir -p data/raw
ln -s ../../../pj2-image-classification/data/raw/food-101-coursework-6classes data/raw/
ln -s ../../../pj2-image-classification/data/raw/imagenette2-320 data/raw/
bash scripts/prepare_data.sh --pj2-manifest ../pj2-image-classification/data/manifest.json \
  --datasets food101 imagenette
```

A 将 Fashion-MNIST 官方训练、测试图片导出为 `data/raw/fashion-mnist/{train,test}/<类别>/<官方分区内原始索引六位补零>.png`，类别目录与 `src/data_prep.py` 的 `FASHION_CLASSES` 一致。准备齐全后省略上例的 `--datasets`，生成最终三数据集清单。仅处理 Fashion-MNIST 时可传 `--datasets fashion_mnist`。Food-101 六类的历史基线见 PJ2，SIFT-BoVW+SVM 测试准确率在 Food-101 / Imagenette 分别为 55.07% / 56.64%；PJ3 同口径对照由 C 在新的训练/验证划分上重跑。

## 文件接口契约（v1）

**包之间只通过文件交接。** 各包可以在自己的模块内复用代码，跨包通过清单和运行目录交接；公共评估通过命令行调用。所有文本文件用 UTF-8，JSON 不写 NaN，CSV 用逗号分隔且含表头。样本路径为相对仓库根目录的 POSIX 路径，标签是类名字符串。JSONL 每行一个对象。

### 1. 清单与数据分析

`data/manifest.json` 顶层为 `schema_version: 1`、`seed: 42`、`val_fraction: 0.1`、`smoke: false`、`datasets`。每个 `datasets[dataset]` 包含有序的 `classes` 数组及 `train`、`val`、`test` 数组；样本形如 `{"path":"data/raw/…/001.png","label":"bag"}`。预测顺序和混淆矩阵类别顺序均以清单为准。

A 同时交付 `outputs/data/split_summary.csv`（`dataset,split,label,count`）、`outputs/data/manifest.sha256` 和尺寸/分布统计，用数据表与文字提供公开报告素材。标准化、词袋以及任何从此数据学习的预处理参数只用训练集拟合；验证集供搜索和选择；冻结配置后跑测试。主比较统一保留验证集，最终拟合仍只用训练集。

### 2. 方法产物与预测

每次运行写入 `outputs/runs/<dataset>/<family>/<run_id>/`。四类 `family` 固定为 `pixel`、`shallow`、`cnn`、`transformer`，`run_id` 由小写字母、数字、下划线、连字符组成，以字母或数字开头；数据集、家族、运行名三元组唯一。每组选中配置交付：

| 文件 | 格式 |
|---|---|
| `config.json` | `schema_version,dataset,family,run_id,seed,manifest_sha256,smoke,hyperparameters,training,environment,command`。记录复现命令、预训练来源/权重版本、模型参数口径、图像尺寸、增强、批大小、优化器、训练时间、设备/内存或显存、线程数及依赖实际版本；适用项都需填。正式运行 `smoke: false` |
| `pred.json` | `schema_version,dataset,family,run_id,seed,manifest_sha256,split,classes,paths,y_pred,model_params,timing`。固定 `split: "test"`，`paths` 为清单中整个测试集按顺序排列的路径数组，`y_pred` 为同序类名。摘要字段取清单原始字节 SHA-256 |
| `train.jsonl` | 每行 `schema_version,dataset,family,run_id,seed,trial_id,stage,step,elapsed_seconds,loss,accuracy,macro_f1,hyperparameters`。每个候选都有验证行，深度模型按 epoch 记录训练/验证，浅层模型可每试验记录一次；`stage` 为 `train` 或 `val`，`step` 从 1 开始，`elapsed_seconds` 为该候选到当前步骤的累计秒数，缺失指标为 `null`，分数为 0–1 |

`timing` 字段为 `device,batch_size,warmup_passes,timed_passes,timed_images,elapsed_seconds`。主速度表使用同一台 CPU、单线程、batch 1，先完整预热 1 遍，再计时完整测试集 3 遍。输入为已解码图像，计时包括缩放/归一化、特征提取、模型前向和选类，磁盘读取、解码、模型加载移到计时外。GPU 可另报，标记硬件并同步计时。吞吐量为三遍样本总数除以累计秒数。

`model_params` 为预测时存储的已拟合或预训练标量数。线性模型计权重和偏置，使用已拟合标准化时计均值和缩放；BoVW 加词典中心，核 SVM 加支持向量、对偶系数及截距；深度模型计全部权重（含冻结参数），排除优化器状态与训练缓存。配置中分项注明组成，深度模型另记可训练参数量。

### 3. 公共评估产物

```bash
run=outputs/runs/food101/cnn/resnet18
python3 src/evaluate.py --manifest data/manifest.json --pred "$run/pred.json" --output-dir "$run"
```

| 文件 | 格式 |
|---|---|
| `metrics.csv` | 一行测试结果，表头为 `dataset,family,run_id,split,seed,manifest_sha256,n_test,accuracy,macro_f1,images_per_second,model_params,device,batch_size,warmup_passes,timed_passes,timed_images,elapsed_seconds`。Accuracy 与全类别 Macro-F1 存 0–1，F1 的分母为 0 时记 0，报告可转百分数 |
| `confusion.csv` | 第一列 `true_label`，其后为有序类名列；行是真值、列是预测，值为整数计数 |
| `errors.jsonl` | 逐条导出所有误分类，字段 `path,true_label,pred_label`，顺序同测试集。有正确预测且无误分类时文件为空 |
| `error_notes.md` | 包内手写素材，列主要易混类、代表样例、可能成因与可验证的改进；图像在本地按路径查看 |

组长将正式指标合并到 `outputs/compare.csv`，沿用相同表头，并依据混淆矩阵和错误样例归纳跨方法差异。公开仓库保留统计、日志、可发布的结果表；原始数据、密钥、模型缓存与含原图的样例图留在本地。最终报告所需的错误样例图在本地生成。

## 快速开始

```bash
bash scripts/smoke.sh                    # 标准库，三个数据集标识 × 四类方法
bash scripts/check.sh                    # 契约与错序预测拒绝验证
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
bash scripts/build_report.sh pdf         # 需要 pandoc、LibreOffice 与中文字体
bash scripts/build_report.sh docx        # 需要 pandoc
bash scripts/build_handoff.sh            # 由分工 Markdown 重新生成 DOCX
```

合成样例的图像、预测、计时和参数量是固定测试夹具。正式训练脚本、实验结果和报告实测内容由包 A–E 及组长在后续 PR 中补齐。报告章节见 [report](report/)，认领见 [分工说明](docs/分工说明.md)，PR 流程见 [CONTRIBUTING](CONTRIBUTING.md)。

最终归档时，按待确认的 e-learning 口径，把报告 PDF、源代码与依赖清单、各运行目录中的训练日志和指标表，以及 `outputs/compare.csv` 放入 `学号_姓名_PJ3.zip`。报告引用相应的清单哈希和仓库提交，并注明实际运行环境与依赖版本。若沿用指导文档的 DOCX 命名，可用 `bash scripts/build_report.sh docx Project3-14-1.docx` 生成。
