# PJ2 基线统一口径结果（B 包）

所有数字由 `experiments/collect_baselines.py` 从运行目录汇总生成，未手工抄写。
主表采用 A 的统一清单；需要学习的标准化与 BoVW 词典只用训练集拟合，表示与分类器配置按验证集 Macro-F1 选择，锁定后只在测试集评估一次。

## 选定配置与测试结果

| 数据集 | 基线 | 运行名 | 选中配置 | 验证 Macro-F1 | Accuracy | Macro-F1 | CPU 图/秒 | 参数量 |
|---|---|---|---|---:|---:|---:|---:|---:|
| Food-101 六类 | 全局 HSV 直方图 | `hsv-hist` | `hsv-bins32-rbf-svm-c1` | 37.61% | 39.53% | 39.35% | 1080.17 | 397,541 |
| Food-101 六类 | 局部 SIFT/BoVW | `sift-bovw` | `sift-bovw-k256-rbf-svm-c1` | 55.68% | 59.93% | 60.03% | 22.13 | 1,015,699 |
| Imagenette 320 | 全局 HSV 直方图 | `hsv-hist` | `hsv-bins32-rbf-svm-c10` | 41.45% | 42.57% | 42.45% | 952.48 | 845,802 |
| Imagenette 320 | 局部 SIFT/BoVW | `sift-bovw` | `sift-bovw-k128-rbf-svm-c1` | 59.63% | 60.33% | 60.20% | 34.24 | 1,051,309 |

计时口径：同一台 CPU、单线程、batch 1，完整测试集预热 1 遍后计时 3 遍，从已解码图像计至选类（含颜色转换/灰度化、特征计算、标准化和选类）；磁盘读取、解码、模型加载和词典拟合在计时之外。

## 验证集：特征表示的影响

每个单元格为该特征配置下 6 种分类器中最高的验证 Macro-F1。

| 数据集 | 基线 | 候选 | 验证 Macro-F1 | 选中 |
|---|---|---|---:|---|
| Food-101 六类 | 全局 HSV 直方图 | bins=8 | 34.96% | 否 |
| Food-101 六类 | 全局 HSV 直方图 | bins=16 | 36.82% | 否 |
| Food-101 六类 | 全局 HSV 直方图 | bins=32 | 37.61% | 是 |
| Food-101 六类 | 局部 SIFT/BoVW | K=64 | 52.70% | 否 |
| Food-101 六类 | 局部 SIFT/BoVW | K=128 | 54.44% | 否 |
| Food-101 六类 | 局部 SIFT/BoVW | K=256 | 55.68% | 是 |
| Imagenette 320 | 全局 HSV 直方图 | bins=8 | 40.94% | 否 |
| Imagenette 320 | 全局 HSV 直方图 | bins=16 | 40.40% | 否 |
| Imagenette 320 | 全局 HSV 直方图 | bins=32 | 41.45% | 是 |
| Imagenette 320 | 局部 SIFT/BoVW | K=64 | 56.89% | 否 |
| Imagenette 320 | 局部 SIFT/BoVW | K=128 | 59.63% | 是 |
| Imagenette 320 | 局部 SIFT/BoVW | K=256 | 59.62% | 否 |

## 验证集：分类器家族的最优验证 Macro-F1

每个单元格为该分类器家族在全部特征配置中的最高验证 Macro-F1。

| 数据集 | 基线 | kNN (k=5) | RBF SVM | 逻辑回归 |
|---|---|---:|---:|---:|
| Food-101 六类 | 全局 HSV 直方图 | 26.07% | 37.61% | 33.37% |
| Food-101 六类 | 局部 SIFT/BoVW | 36.35% | 55.68% | 48.61% |
| Imagenette 320 | 全局 HSV 直方图 | 34.20% | 41.45% | 34.76% |
| Imagenette 320 | 局部 SIFT/BoVW | 40.82% | 59.63% | 56.07% |

## 训练与选择耗时

| 数据集 | 基线 | 特征提取 | 词典拟合 | 分类器搜索 | 合计 |
|---|---|---:|---:|---:|---:|
| Food-101 六类 | 全局 HSV 直方图 | 3.7 s | 0.0 s | 8.7 s | 12.4 s |
| Food-101 六类 | 局部 SIFT/BoVW | 116.8 s | 6.8 s | 10.5 s | 134.1 s |
| Imagenette 320 | 全局 HSV 直方图 | 4.7 s | 0.0 s | 34.1 s | 38.8 s |
| Imagenette 320 | 局部 SIFT/BoVW | 155.0 s | 9.5 s | 42.6 s | 207.1 s |

局部基线的“特征提取”包含描述子采样（首 50 个/训练图）与训练/验证集全部图像的编码耗时，
分类器搜索包含 3 个词表 × 6 个分类器的拟合与验证评估。环境与逐候选记录分别在
各运行的 `config.json` 与 `train.jsonl`。

## 主要易混类别

| 数据集 | 基线 | 真实类 → 预测类（前 3） |
|---|---|---|
| Food-101 六类 | 全局 HSV 直方图 | sushi → tacos（64）、takoyaki → tacos（43）、tuna_tartare → tiramisu（43） |
| Food-101 六类 | 局部 SIFT/BoVW | takoyaki → tacos（54）、tacos → takoyaki（40）、waffles → tuna_tartare（32） |
| Imagenette 320 | 全局 HSV 直方图 | church → French horn（61）、gas pump → garbage truck（59）、chain saw → tench（54） |
| Imagenette 320 | 局部 SIFT/BoVW | chain saw → tench（64）、gas pump → garbage truck（58）、English springer → tench（52） |

## 复现

清单 SHA-256：`81566c711390e79df0a0d899954ddc5ad2bd12157e848bdf734bb9670c773bc2`；主种子 42。环境：Intel i5-14600K、Python 3.13.9、NumPy 2.3.5、scikit-learn 1.9.1、OpenCV 5.1.0.95。

```bash
for dataset in food101 imagenette; do
    python experiments/pj2_baselines.py --dataset "$dataset" --family global --workers 4
    python experiments/pj2_baselines.py --dataset "$dataset" --family local --workers 4
done
python experiments/collect_baselines.py
```

运行产物位于 `outputs/runs/<dataset>/{global,local}/<run_id>/`，包含 `config.json`、`pred.json`、`train.jsonl`、`metrics.csv`、`confusion.csv`、`errors.jsonl` 与 `error_notes.md`。
