# Imagenette 深度特征误差分析

3925 张测试图共有 46 张误分。混淆最多的方向是 gas pump → chain saw（5 张），其次是 chain saw → gas pump（4 张）和 cassette player → chain saw（3 张）。

- `data/raw/imagenette2-320/val/n03425413/n03425413_14682.JPEG` 只展示加油机控制面板的一部分，旋钮和锈蚀金属占据画面主体。该类另一个错例 `n03425413_8441.JPEG` 只展示油枪和软管。
- `data/raw/imagenette2-320/val/n03000684/n03000684_25302.JPEG` 的前景包括多人和树木，链锯在画面下方，所占面积小。
- `data/raw/imagenette2-320/val/n02979186/n02979186_13510.JPEG` 的卡带播放器位于画面下缘，中央区域由人物与暗背景构成。

这些样例提示局部机械结构相似和主体偏离画面中央可能是诱因。可在验证集中按主体面积和位置标记这三类样本，再比较默认中央裁剪与保留完整画面的等比缩放加填充，按组复核召回率及混淆计数。完整测试错误和计数见 `errors.jsonl` 与 `confusion.csv`。
