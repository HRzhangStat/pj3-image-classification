# Food-101 深度特征误差分析

1500 张测试图共有 198 张误分。混淆最多的方向是 tacos → tuna_tartare（18 张），其次是 tuna_tartare → tacos（15 张）和 sushi → tuna_tartare（13 张）。

- `data/raw/food-101-coursework-6classes/images/tacos/1124625.jpg` 中，画面主要由切碎的馅料、蔬菜和酱汁组成，饼皮边界只占较小面积。
- `data/raw/food-101-coursework-6classes/images/tuna_tartare/2132798.jpg` 中，切丁的金枪鱼配绿叶、淋酱和浅色脆片，与上面的 taco 样例共享颜色和局部形状。
- `data/raw/food-101-coursework-6classes/images/sushi/1230335.jpg` 在同一画面放了数个餐盘，菜品主体分布在不同位置，中央区域包含鱼肉和配料。

这些样例提示局部食材相似、饼皮或卷状轮廓占比小，以及多个餐盘同时出现，可能使全局平均池化后的向量难以保留类别所需的空间区分。可用验证集对比默认中心裁剪与保留全图的等比缩放加填充，在相同骨干与分类器设置下分别核对这三对类别的误分数和各类召回率。完整测试错误和计数可从 `errors.jsonl` 与 `confusion.csv` 追溯。
