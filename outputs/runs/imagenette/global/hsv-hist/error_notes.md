# imagenette 全局颜色基线误差分析

3925 张测试图共有 2254 张误分。

误分最多的方向：
- church → French horn 共 61 张，样例 `data/raw/imagenette2-320/val/n03028079/ILSVRC2012_val_00007400.JPEG`。
- gas pump → garbage truck 共 59 张，样例 `data/raw/imagenette2-320/val/n03425413/ILSVRC2012_val_00007471.JPEG`。
- chain saw → tench 共 54 张，样例 `data/raw/imagenette2-320/val/n03000684/ILSVRC2012_val_00026061.JPEG`。
- gas pump → French horn 共 50 张，样例 `data/raw/imagenette2-320/val/n03425413/n03425413_10572.JPEG`。
- English springer → tench 共 49 张，样例 `data/raw/imagenette2-320/val/n02102040/ILSVRC2012_val_00040140.JPEG`。

观察与可能成因：全局颜色直方图只统计色调、饱和度和明度的边缘分布，不保留纹理、形状和空间位置；颜色相近的类别（例如食物中相近的烹饪色或物体类别中相近的草地、天空背景）会被映射到相似的全局分布。

可验证的改进：固定同一训练/验证/测试划分，在验证集上比较增加空间分块或改用颜色矩/局部几何核等变体，并核对上述混淆对的误分数与各类召回率是否下降。
