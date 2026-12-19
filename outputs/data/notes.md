# 数据划分与质量核查

数据沿用 PJ2 的 Food-101 课程六类和 Imagenette 320；不重新划分测试集。
清单为 正式数据，种子为 42。
按 classes 顺序逐类处理，类内路径排序后使用同一个 random.Random(42) 洗牌，
每类取 max(1, n // 10) 张验证，其余训练；最终训练、验证各按路径排序。
测试集的路径、标签及顺序保持不变。三个分区无路径交集，各分区无重复路径，
训练与验证的带标签样本并集已与 PJ2 训练集逐项核对。

PJ2 清单 SHA-256：5fc15b35c876e5992eee8a92c6af103074d7c523e7625043fb26d1bfcd57dc6e

PJ3 清单 SHA-256：81566c711390e79df0a0d899954ddc5ad2bd12157e848bdf734bb9670c773bc2

逐张执行 Pillow verify 和 load，损坏或无法解码图片 0 张，
非 RGB 图片 242 张，详见 anomalies.csv。
所有样本原样保留，没有删除或替换图片。建议各模型在读取非 RGB 图片时统一转 RGB，
尺寸缩放和归一化由各模型执行；任何需要拟合的预处理仅使用训练集。
尺寸统计只包含成功解码的图像；宽高单位为像素。

统计见 split_summary.csv 与 size_summary.csv。原图和正式清单留本地。
复现：bash scripts/prepare_data.sh --pj2-manifest <PJ2目录>/data/manifest.json
