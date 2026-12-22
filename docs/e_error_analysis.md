# E 包跨方法误差分析素材

数字直接由各运行目录的 `pred.json` 与同一份 A 清单计算；没有人工修正。

## food101

B headline method by test accuracy: **B-local**.

### Test error counts and overlaps

| method | accuracy | macro-F1 | errors |
|---|---:|---:|---:|
| B-global | 0.3953 | 0.3935 | 907 |
| B-local | 0.5993 | 0.6003 | 601 |
| C | 0.8680 | 0.8683 | 198 |
| D | 0.9380 | 0.9383 | 93 |
| E | 0.9720 | 0.9720 | 42 |

Compared with B-local, C/D/E correct 472, 535, and 565 of its errors respectively; new errors are 69, 27, and 6.
ViT vs ResNet: shared errors 23; ViT-only errors 19; ResNet-only errors 70.

### Top confusion pairs

- B-global: sushi→tacos (64), takoyaki→tacos (43), tuna_tartare→tiramisu (43), waffles→takoyaki (43), tacos→takoyaki (40)
- B-local: takoyaki→tacos (54), tacos→takoyaki (40), waffles→tuna_tartare (32), tiramisu→tuna_tartare (31), sushi→tuna_tartare (28)
- C: tacos→tuna_tartare (18), tuna_tartare→tacos (15), sushi→tuna_tartare (13), sushi→tacos (12), takoyaki→tuna_tartare (12)
- D: sushi→tuna_tartare (12), tacos→tuna_tartare (11), takoyaki→tuna_tartare (7), takoyaki→tacos (5), tuna_tartare→tacos (5)
- E: tuna_tartare→tacos (5), tuna_tartare→sushi (5), sushi→tacos (4), tacos→tuna_tartare (4), takoyaki→tuna_tartare (4)

### Typical error sample list

- **B-local**: `data/raw/food-101-coursework-6classes/images/sushi/101625.jpg` (sushi→takoyaki); `data/raw/food-101-coursework-6classes/images/sushi/1032052.jpg` (sushi→tacos); `data/raw/food-101-coursework-6classes/images/sushi/1032351.jpg` (sushi→tacos); `data/raw/food-101-coursework-6classes/images/sushi/105070.jpg` (sushi→takoyaki); `data/raw/food-101-coursework-6classes/images/sushi/1080963.jpg` (sushi→takoyaki)
- **C**: `data/raw/food-101-coursework-6classes/images/sushi/105070.jpg` (sushi→tacos); `data/raw/food-101-coursework-6classes/images/sushi/110811.jpg` (sushi→waffles); `data/raw/food-101-coursework-6classes/images/sushi/1119011.jpg` (sushi→takoyaki); `data/raw/food-101-coursework-6classes/images/sushi/1130590.jpg` (sushi→takoyaki); `data/raw/food-101-coursework-6classes/images/sushi/1143615.jpg` (sushi→takoyaki)
- **D**: `data/raw/food-101-coursework-6classes/images/sushi/105070.jpg` (sushi→tuna_tartare); `data/raw/food-101-coursework-6classes/images/sushi/110811.jpg` (sushi→waffles); `data/raw/food-101-coursework-6classes/images/sushi/167716.jpg` (sushi→tuna_tartare); `data/raw/food-101-coursework-6classes/images/sushi/1795747.jpg` (sushi→waffles); `data/raw/food-101-coursework-6classes/images/sushi/2238477.jpg` (sushi→tiramisu)
- **E**: `data/raw/food-101-coursework-6classes/images/sushi/1080963.jpg` (sushi→tuna_tartare); `data/raw/food-101-coursework-6classes/images/sushi/110811.jpg` (sushi→waffles); `data/raw/food-101-coursework-6classes/images/sushi/115156.jpg` (sushi→waffles); `data/raw/food-101-coursework-6classes/images/sushi/14316.jpg` (sushi→takoyaki); `data/raw/food-101-coursework-6classes/images/sushi/167716.jpg` (sushi→tacos)


## imagenette

B headline method by test accuracy: **B-local**.

### Test error counts and overlaps

| method | accuracy | macro-F1 | errors |
|---|---:|---:|---:|
| B-global | 0.4257 | 0.4245 | 2254 |
| B-local | 0.6033 | 0.6020 | 1557 |
| C | 0.9883 | 0.9883 | 46 |
| D | 0.9839 | 0.9839 | 63 |
| E | 0.9982 | 0.9982 | 7 |

Compared with B-local, C/D/E correct 1521, 1507, and 1551 of its errors respectively; new errors are 10, 13, and 1.
ViT vs ResNet: shared errors 6; ViT-only errors 1; ResNet-only errors 57.

### Top confusion pairs

- B-global: church→French horn (61), gas pump→garbage truck (59), chain saw→tench (54), gas pump→French horn (50), English springer→tench (49)
- B-local: chain saw→tench (64), gas pump→garbage truck (58), English springer→tench (52), tench→English springer (45), gas pump→cassette player (44)
- C: gas pump→chain saw (5), chain saw→gas pump (4), cassette player→chain saw (3), chain saw→French horn (3), chain saw→cassette player (3)
- D: cassette player→gas pump (6), chain saw→French horn (4), chain saw→gas pump (4), chain saw→cassette player (4), cassette player→French horn (3)
- E: cassette player→French horn (2), chain saw→garbage truck (1), gas pump→chain saw (1), gas pump→church (1), golf ball→parachute (1)

### Typical error sample list

- **B-local**: `data/raw/imagenette2-320/val/n01440764/ILSVRC2012_val_00009111.JPEG` (tench→church); `data/raw/imagenette2-320/val/n01440764/ILSVRC2012_val_00030740.JPEG` (tench→English springer); `data/raw/imagenette2-320/val/n01440764/n01440764_10040.JPEG` (tench→English springer); `data/raw/imagenette2-320/val/n01440764/n01440764_10042.JPEG` (tench→English springer); `data/raw/imagenette2-320/val/n01440764/n01440764_10211.JPEG` (tench→church)
- **C**: `data/raw/imagenette2-320/val/n02102040/n02102040_1910.JPEG` (English springer→chain saw); `data/raw/imagenette2-320/val/n02979186/ILSVRC2012_val_00035482.JPEG` (cassette player→chain saw); `data/raw/imagenette2-320/val/n02979186/n02979186_13510.JPEG` (cassette player→chain saw); `data/raw/imagenette2-320/val/n02979186/n02979186_13740.JPEG` (cassette player→French horn); `data/raw/imagenette2-320/val/n02979186/n02979186_15972.JPEG` (cassette player→garbage truck)
- **D**: `data/raw/imagenette2-320/val/n01440764/n01440764_15560.JPEG` (tench→golf ball); `data/raw/imagenette2-320/val/n01440764/n01440764_190.JPEG` (tench→chain saw); `data/raw/imagenette2-320/val/n02102040/n02102040_1910.JPEG` (English springer→golf ball); `data/raw/imagenette2-320/val/n02979186/ILSVRC2012_val_00035482.JPEG` (cassette player→garbage truck); `data/raw/imagenette2-320/val/n02979186/n02979186_10041.JPEG` (cassette player→gas pump)
- **E**: `data/raw/imagenette2-320/val/n02979186/n02979186_13510.JPEG` (cassette player→French horn); `data/raw/imagenette2-320/val/n02979186/n02979186_13740.JPEG` (cassette player→French horn); `data/raw/imagenette2-320/val/n03000684/n03000684_13920.JPEG` (chain saw→garbage truck); `data/raw/imagenette2-320/val/n03425413/n03425413_20130.JPEG` (gas pump→chain saw); `data/raw/imagenette2-320/val/n03425413/n03425413_23312.JPEG` (gas pump→church)

