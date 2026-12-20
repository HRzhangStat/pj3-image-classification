# imagenette 局部 SIFT/BoVW基线误差分析

3925 张测试图共有 1557 张误分。

误分最多的方向：
- chain saw → tench 共 64 张，样例 `data/raw/imagenette2-320/val/n03000684/ILSVRC2012_val_00046651.JPEG`。
- gas pump → garbage truck 共 58 张，样例 `data/raw/imagenette2-320/val/n03425413/ILSVRC2012_val_00004860.JPEG`。
- English springer → tench 共 52 张，样例 `data/raw/imagenette2-320/val/n02102040/ILSVRC2012_val_00026521.JPEG`。
- tench → English springer 共 45 张，样例 `data/raw/imagenette2-320/val/n01440764/ILSVRC2012_val_00030740.JPEG`。
- gas pump → cassette player 共 44 张，样例 `data/raw/imagenette2-320/val/n03425413/ILSVRC2012_val_00032250.JPEG`。

观察与可能成因：BoVW 只保留视觉词的出现频数，丢弃了描述子的空间关系与几何布局；纹理平坦或背景杂乱的类别关键点少、直方图稀疏，纹理或局部形状相近的类别容易混淆。空描述子统一编码为零直方图，不产生 NaN，但这类样本对分类器没有区分信息。

可验证的改进：固定同一训练/验证/测试划分，在验证集上比较增加空间分块或改用颜色矩/局部几何核等变体，并核对上述混淆对的误分数与各类召回率是否下降。
