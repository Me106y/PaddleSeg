# weights/ —— 论文可复现权重归档

配套运行手册：`docs/experiment-runbook.md`（环境、逐行复算命令、`_9` 的陷阱、结构对照）。

这里放 **DigiBoard (IEEE TMC)** 两张表所对应的 checkpoint（随仓库入库，`.gitignore` 对
`weights/*/model.pdparams`、`weights/*/model.pdstates` 开了例外）。
运行前先把**仓库根**放到 `PYTHONPATH` 最前，否则会 import 到 site-packages 里的上游
paddleseg 2.8.0，报 `XXX was not found`：

```bash
export PYTHONPATH=/path/to/PaddleSeg
python tools/val.py --config configs/quick_start/repvit_v8_7.yml \
  --model_path weights/repvit_v8_7/model.pdparams --calc_restoration
```

## 归档清单

| 归档目录 | 配置 | 模型类 | 论文行 | 结构实证（逐键解包） |
|---|---|---|---|---|
| `deeplabv3p_resnet18_os8/` | `configs/paper/table3_deeplabv3p.yml` | `DeepLabV3P` + `ResNet18_vd` | TABLE III · DeepLabV3p | 201 键；`head.decoder.conv.weight (2,256,1,1)` → `num_classes: 2` ✓ |
| `pp_liteseg_stdc2/` | `configs/paper/table3_pp_liteseg.yml` | `PPLiteSeg` + `STDCNet` | TABLE III · PP-LiteSeg | 371 键；`backbone.features.*` + `ppseg_head.arm_list.*.conv_xy_atten`（UAFM）✓ |
| `repvit_v8_7/` | `configs/quick_start/repvit_v8_7.yml` | `MobileSegV2` + `RepViTBackboneV8` | TABLE III Ours · TABLE VI 末行 | `cm`: stages + aspp_convs×3 + global_context，fusion 768 = 128×6 |
| `repvit_v8_9/` | `configs/quick_start/repvit_v8_9.yml` | **原类缺失**（含 `input_conv` 的变体） | TABLE VI · +GAM+PPM(124)+ASPP+FM | `cm`: input_conv + stages + aspp_convs×3 + global_context，fusion 640 = 128×5 |
| `repvit_v8_15/` | `configs/quick_start/repvit_v8_15.yml`（`type: MobileSegV4`） | `MobileSegV4` + `RepViTBackboneV8` | TABLE VI · +GAM+ASPP | `cm`: 仅 aspp_convs(6,12,18)，fusion 384 = 128×3（ASPP-only） |
| `repvit_v8_16/` | `configs/quick_start/repvit_v8_16.yml` | `MobileSegV9` + `RepViTBackboneV8` | TABLE VI · +GAM+PPM(1236)+FM | `cm`: 仅 ppm_convs(1,2,3,6)×4，fusion 672 |

## 已知差异（照实记录）

- `repvit_v8_9`：权重在手，但**产生它的类代码**（`input_conv` 变体）不在仓库里，需从
  `消融实验.md`「3.PPM不进行逐元素相加和ASPP以及自身进行拼接」小节取回后才可加载。
- `repvit_v8_15`：原记录写 `type: MobileSegV9`，与 ASPP-only 权重不符；yml 已按权重结构
  改指 `MobileSegV4`（2026-10-13），改动理由写在 yml 注释里。
- `repvit_v8_15` / `_16` 的权重键层面不含 `global_context`，即实际训练件为纯 ASPP / 纯 PPM，
  与表行名「+GAM…」的叙事标签不完全对应——权重原生事实。
- `deeplabv3p_resnet18_os8` / `pp_liteseg_stdc2` 只有 `model.pdparams`（无 `.pdstates`），
  只能做验证/复算，不能续训。

## 数据集

两张表都在 **PP-HumanSeg14K** 上跑（`data/portrait14k`，2431 张验证图；16K 口径为 2779 张）。
数据集不入 git，需另备。
