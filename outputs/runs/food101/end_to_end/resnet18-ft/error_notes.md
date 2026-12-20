# Food-101 六类 · ResNet-18 微调误差

测试集 1,500 张，误分 93 张。其中 36 张被判为 tuna_tartare，占全部错误的 38.7%。最常见的三个方向为 sushi → tuna_tartare（12 张）、tacos → tuna_tartare（11 张）、takoyaki → tuna_tartare（7 张）。tuna_tartare 本类召回率为 237/250（94.8%），精确率为 237/273（86.8%）。主要问题是其他类别被吸收到这一类。

## 逐图核查

- `data/raw/food-101-coursework-6classes/images/sushi/105070.jpg`（sushi → tuna_tartare）。白盘中两块食物的顶部覆盖碎粒和海苔丝，侧面呈金黄色，米粒与卷层不明显。
- `data/raw/food-101-coursework-6classes/images/tacos/1453145.jpg`（tacos → tuna_tartare）。图中两张饼皮卷起，内馅大多被遮住，旁边有生菜和玉米。饼皮清晰可见，单靠“看不到饼皮”无法解释此例。
- `data/raw/food-101-coursework-6classes/images/takoyaki/1348805.jpg`（takoyaki → tacos）。葱花和浅色酱汁遮住部分丸子轮廓。C 的固定特征模型答对了这张图。

## 可检验的解释

配料覆盖和非典型摆盘可能削弱区分菜品的形状线索。可只在验证集按主体轮廓是否完整、表面配料覆盖程度分组，对比各组误判为 tuna_tartare 的比例，并检查等比缩放加填充能否改善形状信息保留。上述判断来自个例，尚需分组验证。

与 C 的 `resnet18-linear` 按测试路径逐张配对，D 纠正 125 张，新增 20 张错误，另有 73 张两者都错。具体方向及样本顺序见同目录的 `confusion.csv` 和 `errors.jsonl`。
