# food101 局部 SIFT/BoVW基线误差分析

1500 张测试图共有 601 张误分。

误分最多的方向：
- takoyaki → tacos 共 54 张，样例 `data/raw/food-101-coursework-6classes/images/takoyaki/1163070.jpg`。
- tacos → takoyaki 共 40 张，样例 `data/raw/food-101-coursework-6classes/images/tacos/1044043.jpg`。
- waffles → tuna_tartare 共 32 张，样例 `data/raw/food-101-coursework-6classes/images/waffles/1035338.jpg`。
- tiramisu → tuna_tartare 共 31 张，样例 `data/raw/food-101-coursework-6classes/images/tiramisu/1127862.jpg`。
- sushi → tuna_tartare 共 28 张，样例 `data/raw/food-101-coursework-6classes/images/sushi/1595206.jpg`。

观察与可能成因：BoVW 只保留视觉词的出现频数，丢弃了描述子的空间关系与几何布局；纹理平坦或背景杂乱的类别关键点少、直方图稀疏，纹理或局部形状相近的类别容易混淆。空描述子统一编码为零直方图，不产生 NaN，但这类样本对分类器没有区分信息。

可验证的改进：固定同一训练/验证/测试划分，在验证集上比较增加空间分块或改用颜色矩/局部几何核等变体，并核对上述混淆对的误分数与各类召回率是否下降。
