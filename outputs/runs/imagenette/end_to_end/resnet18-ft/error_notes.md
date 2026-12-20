# Imagenette · ResNet-18 微调误差

测试集 3,925 张，误分 63 张。单个方向中 cassette player → gas pump 最多（6 张）。chain saw 有 14 张误分，其中各有 4 张被分到 French horn、cassette player 和 gas pump。三个方向共占该类错误的 12/14。

## 逐图核查

- `data/raw/imagenette2-320/val/n02979186/n02979186_10041.JPEG`（cassette player → gas pump）。左侧是一排盒式磁带，右侧是带圆孔的唱片封套，播放器本体不明显。固定特征模型在该图上预测正确。
- `data/raw/imagenette2-320/val/n03000684/n03000684_17200.JPEG`（chain saw → French horn）。冰雕占据中央大部分画面，使用工具的人位于左下角，链锯只占很小区域。固定特征模型在该图上预测正确。
- `data/raw/imagenette2-320/val/n03000684/n03000684_13920.JPEG`（chain saw → gas pump）。树干、作业人员与红色车辆同时出现，人物手中的工具很小。两种 ResNet-18 方法在这张图上都未判对。

## 可检验的解释

当主体较小、偏离中心或只有关联物品可见时，模型可能较多依赖背景。可在验证集标注主体可见性、相对面积与位置，在保持权重不变的情况下比较中心裁剪与全图等比缩放加填充，分别统计小主体和偏心主体的召回变化。对播放器本体不可见的样本，另行核查标签与画面的一致性，保留原清单和所有测试样本。

与 C 的 `resnet18-linear` 按测试路径逐张配对，D 纠正 15 张，新增 32 张错误，另有 31 张两者都错。净增加 17 张错误，对应准确率下降 0.43 个百分点。具体方向及样本顺序见同目录的 `confusion.csv` 和 `errors.jsonl`。
