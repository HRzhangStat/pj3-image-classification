# food101 全局颜色基线误差分析

1500 张测试图共有 907 张误分。

误分最多的方向：
- sushi → tacos 共 64 张，样例 `data/raw/food-101-coursework-6classes/images/sushi/1032052.jpg`。
- takoyaki → tacos 共 43 张，样例 `data/raw/food-101-coursework-6classes/images/takoyaki/1115909.jpg`。
- tuna_tartare → tiramisu 共 43 张，样例 `data/raw/food-101-coursework-6classes/images/tuna_tartare/1037880.jpg`。
- waffles → takoyaki 共 43 张，样例 `data/raw/food-101-coursework-6classes/images/waffles/102624.jpg`。
- tacos → takoyaki 共 40 张，样例 `data/raw/food-101-coursework-6classes/images/tacos/1023947.jpg`。

观察与可能成因：全局颜色直方图只统计色调、饱和度和明度的边缘分布，不保留纹理、形状和空间位置；颜色相近的类别（例如食物中相近的烹饪色或物体类别中相近的草地、天空背景）会被映射到相似的全局分布。

可验证的改进：固定同一训练/验证/测试划分，在验证集上比较增加空间分块或改用颜色矩/局部几何核等变体，并核对上述混淆对的误分数与各类召回率是否下降。
