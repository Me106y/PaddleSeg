# configs/paper：论文表格对应的配置

这个目录把论文《DigiBoard: Occlusion-Free Whiteboard Digitization at the Edge》两张实验表的每一行，对应到一个可以直接运行的配置。表里的数值来自本地实验记录（`消融实验.md`），这里按“一行一个文件”整理成了配置和复现结果。

数据集使用 `PP-HumanSeg14K`（`data/portrait14k`），`num_classes: 2`，输入为 256×144。

---

## Table 3 · 性能对比（6 行）

| 论文行 | 本目录配置 | 实测 mIoU | 原始记录 |
|---|---|---|---|
| DeepLabV3p | `table3_deeplabv3p.yml` | 0.8806 | `消融实验.md` → `Deeplabv3p` |
| BiSeNetV2 | `table3_bisenetv2.yml` | 0.8882 | → `BisnetV2` |
| PP-HumanSegV2-Lite | `table3_pp_humansegv2_lite.yml` | 0.8631 | `workerlog.0` 2026-01-23 |
| PP-LiteSeg | `table3_pp_liteseg.yml` | 0.8294 | → `PP_LiteSeg` |
| EfficientFormerV2-Seg | `table3_efficientformerv2_seg.yml` | 0.8932 | `workerlog.0` run 84 |
| **Ours** | `table3_ours.yml` | **0.9096** | `消融实验.md` → `1.PPM和ASPP拼接` |

## Table 7 · 分割模型消融（7 行）

| 论文行 | 配置（`configs/quick_start/`） | 实测 mIoU | 原始记录 |
|---|---|---|---|
| RepViT-Baseline | `repvit_v7.yml` | 0.8848 | `结果.md` → Repvit version7 |
| + GAM | `repvit_v8_20.yml` | 0.8893 | `消融实验.md` → `只有GAM` |
| + GAM + ASPP | `repvit_v8_15.yml` | 0.9044 | → `5.只有ASPP` |
| + GAM + PPM(1236) + FM | `repvit_v8_16.yml` | 0.9023 | → `只有PPM` |
| + GAM + PPM(1236) + ASPP + FM | `repvit_v8_18.yml` | 0.8909 | → `RepViT+GAM+PPM(1236)+ASPP+FM` |
| + GAM + PPM(124) + ASPP + FM | `repvit_v8_9.yml` | 0.8941 | → `3.PPM不进行逐元素相加和ASPP以及自身进行拼接` |
| **+ GAM + PPM(124) + ASPP + MSF** | `repvit_v8_7.yml` | **0.9096** | → `1.PPM和ASPP拼接` |

---

## 复现前需要知道的情况

2026-10-13，4 个消融实验的权重（`repvit_v8_7`、`_9`、`_15`、`_16`）已经迁回仓库根目录的 `weights/<run>/`，每个目录包含 `model.pdparams` 和 `model.pdstates`；`repvit_v8_16.yml` 也找回了原件。验证方法示例：

```bash
python tools/val.py --config configs/quick_start/repvit_v8_16.yml \
  --model_path weights/repvit_v8_16/model.pdparams
```

对比实验中的 DeepLabV3p 和 PP-LiteSeg 权重目前仍没有归档。结构核验细节见 `docs/experiment-slimming-plan.html` §6.2。

1. `repvit_v8_16.yml` 已从服务器迁回，是原件。目前只剩 `bisenet_16k.yml` 无法逐字还原：`BisnetV2_16k` 小节里只有训练命令，没有 yml 段。需要时可按同系列模板重建，但这只能算重建，不是还原。
2. `MobileSegV9` 已经安装（PPM-only 版本，与 `_16` 的权重结构一致）。仍缺的类包括 `MobileSegV6`（`repvit_v8_11.yml`）、`MobileSegV7`（`repvit_v8_12.yml`）、骨干类 `RepViTBackboneFinal`（`repvit_final.yml`），以及 `repvit_v8_9` 的原类实现。`repvit_v8_9` 的权重包含 `input_conv` 和 5 分支融合 `(128, 640)`，仓库现有类都对不上；原实现记录在 `消融实验.md` 的 `3.PPM不进行逐元素相加和ASPP以及自身进行拼接` 小节。
3. `MobileSegV4`、`V5`、`V11` 都已注册（v1.3）。注意，`repvit_v8_15.yml` 声明的是 `type: MobileSegV9`，但权重实际为 ASPP-only 结构（即 `MobileSegV4` 的 `ASPPOnlyContextModule`），直接加载会出现键不匹配。运行这一行时，要把 `type` 改为 `MobileSegV4`，或者找到「`5.只有ASPP`」的原类补上。
4. 2026-10-13 已确认一个口径冲突：`repvit_v8_7` 的权重融合层是 `(128, 768)`，即 128×6，对应 `MobileSegV2` 的实现（PPM 三支和 ASPP 三支全部拼接）。`结果.md` 中「V3」的记录不成立，因为 V3 是先逐元素相加，fusion 应为 512。
