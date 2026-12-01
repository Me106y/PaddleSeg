# 实验 Runbook —— DigiBoard 对比 / 消融两表怎么跑

配套文档：`docs/experiment-slimming-plan.html`（方案与执行记录）。权重清单见 `weights/README.md`。

## 0 一句话现状（2026-10-13）

6 个 checkpoint 已在 `weights/`，配置全部到位；**只差 `data/portrait14k` 数据集**就能把下面 5 行真数跑出来。
第 6 行（`repvit_v8_9`）的原类代码仍缺，见 §3。

## 1 环境

训练机（Windows / GPU）按原环境跑即可，关键是**让仓库版 `paddleseg` 优先于 site-packages**：

```bash
export PYTHONPATH=/path/to/PaddleSeg      # PowerShell: $env:PYTHONPATH="C:\...\PaddleSeg"
python -c "import paddleseg, paddle; print(paddleseg.__file__, paddle.__version__)"
```

macOS（Apple Silicon）无 GPU 也可做 CPU 冒烟与结构核验，官方有 arm64 wheel：

```bash
python3 -m venv /tmp/pdvenv39 && /tmp/pdvenv39/bin/pip install \
  "paddlepaddle==3.0.0" "numpy<2" pyyaml opencv-python-headless tqdm \
  filelock scipy prettytable scikit-learn scikit-image six requests
```

> 2026-10-13 已在本机按此建环境实测：`import paddleseg` 通过、6 个 checkpoint 逐键比对、`tools/model_info.py` 复算、`tools/val.py` 与 `tools/train.py` 全流程跑通（合成小数据）。

## 2 复算命令（一个表行一条）

数据放到 `data/portrait14k/`（`train.txt` / `val.txt` + `images/` + `annotations/`）后：

```bash
export PYTHONPATH=$PWD

# TABLE III
python tools/val.py --config configs/paper/table3_deeplabv3p.yml \
  --model_path weights/deeplabv3p_resnet18_os8/model.pdparams
python tools/val.py --config configs/paper/table3_pp_liteseg.yml \
  --model_path weights/pp_liteseg_stdc2/model.pdparams
python tools/val.py --config configs/paper/table3_pp_humansegv2_lite.yml \
  --model_path <PP-HumanSegV2-Lite 权重>          # 该行权重尚未归档
python tools/val.py --config configs/paper/table3_bisenetv2.yml  --model_path <...>
python tools/val.py --config configs/paper/table3_efficientformerv2_seg.yml --model_path <...>
python tools/val.py --config configs/quick_start/repvit_v8_7.yml \
  --model_path weights/repvit_v8_7/model.pdparams   # Ours = 0.9096

# TABLE VI（消融）
python tools/val.py --config configs/quick_start/repvit_v7.yml      --model_path <...>   # RepViT-Baseline
python tools/val.py --config configs/quick_start/repvit_v8_20.yml   --model_path <...>   # +GAM
python tools/val.py --config configs/quick_start/repvit_v8_15.yml \
  --model_path weights/repvit_v8_15/model.pdparams  # +GAM+ASPP（yml type 已改指 MobileSegV4）
python tools/val.py --config configs/quick_start/repvit_v8_16.yml \
  --model_path weights/repvit_v8_16/model.pdparams  # +GAM+PPM(1236)+FM
python tools/val.py --config configs/quick_start/repvit_v8_18.yml   --model_path <...>   # +GAM+PPM(1236)+ASPP+FM
# repvit_v8_9 —— 见 §3，补类之前不要出数
# repvit_v8_7 —— 同 Ours
```

`--calc_restoration` 默认开（PSNR / SSIM / 时序一致性会追加在同一行与下一行）；要关掉传 `False`。

指标复算（不需要数据集）：

```bash
python tools/model_info.py --config configs/quick_start/repvit_v8_7.yml --input_shape 3 256 144
```

## 3 ⚠️ `repvit_v8_9` 的陷阱

`weights/repvit_v8_9` 的真实结构是 `input_conv` + `stages`(PPM×3) + `global_context`，fusion 640 = 128×5，
仓库里**没有对应的模型类**（`repvit_v8_9.yml` 现值 `type: MobileSegV4`，fusion 应为 384）。

**Paddle 的 `set_state_dict` 对缺键/形状不符只告警不报错**，所以直接跑 `tools/val.py` 会正常打印一个 mIoU ——
但 `fusion_conv` 是随机初始化，数字无意义（本机实测：其输出退化为「全背景」预测）。
在补回原类或重训之前，不要引用这一行的任何数值。

原类应在 `消融实验.md`「3.PPM不进行逐元素相加和ASPP以及自身进行拼接」小节；取回后若类名也叫
`MobileSegV9`，装载时需改名或并入同文件以避免注册冲突。

## 4 已验证的结构对照（严格逐键 + 形状）

| 配置 | 权重 | 类 | 结论 |
|---|---|---|---|
| `paper/table3_deeplabv3p.yml` | `weights/deeplabv3p_resnet18_os8/` | `DeepLabV3P` | MATCH · 12.379M / 7.825G（论文 12.38M / 7.825G） |
| `paper/table3_pp_liteseg.yml` | `weights/pp_liteseg_stdc2/` | `PPLiteSeg` | MATCH · 12.076M / 1.303G（论文 12.08M / 1.303G） |
| `quick_start/repvit_v8_7.yml` | `weights/repvit_v8_7/` | `MobileSegV2` | MATCH · 1.970M / 0.103G（论文 1.97M / 0.102G） |
| `quick_start/repvit_v8_15.yml` | `weights/repvit_v8_15/` | `MobileSegV4` | MATCH（`type` 已按权重改指 V4） |
| `quick_start/repvit_v8_16.yml` | `weights/repvit_v8_16/` | `MobileSegV9` | MATCH |
| `quick_start/repvit_v8_9.yml` | `weights/repvit_v8_9/` | 缺 | **MISMATCH**（详见 §3） |

校验脚本可复用：对比 `model.state_dict()` 与 `paddle.load(ckpt)` 的键集合与 shape（不要只看 `set_state_dict` 是否抛异常）。
