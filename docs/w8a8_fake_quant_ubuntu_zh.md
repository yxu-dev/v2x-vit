# V2X-ViT W8A8 Fake Quant Ubuntu 使用指南

本文用于在 Ubuntu 服务器上复现 `quant-w8a8-fake` 分支的 fake quant 推理实验。该实现只模拟 W8A8 量化噪声，不提供真实 INT8 加速。

## 1. 功能范围

当前推理入口新增了三个参数：

```bash
--quant_mode {none,w8a8_fake}
--quant_scope {full,backbone,compression,stcm,hmsa,mswin,fusion_ffn,head}
--print_quant_modules
```

默认 `--quant_mode none`，不启用 fake quant，原有推理行为保持不变。启用 `--quant_mode w8a8_fake` 后，代码会在 checkpoint 加载完成之后、`model.eval()` 之前，把选中 scope 内的 `nn.Conv2d` 和 `nn.Linear` 包装为 W8A8 fake quant wrapper。

`--print_quant_modules` 用于 smoke test：加载模型和 checkpoint，打印当前 scope 选中的可量化模块，然后直接退出，不构建 dataset、不跑完整 AP。

## 2. 推荐目录和环境变量

Ubuntu 上建议先明确这些路径：

```bash
export V2XVIT_ROOT=/path/to/v2x-vit
export CKPT_ROOT=/path/to/checkpoints
export V2XSET_ROOT=/data/v2xset
export V2XVIT_CKPT="${CKPT_ROOT}/v2x-vit-official/v2x-vit"
```

进入仓库并激活环境：

```bash
cd "${V2XVIT_ROOT}"
conda activate v2xvit
```

确认当前分支：

```bash
git branch --show-current
# 期望：quant-w8a8-fake
```

确认 checkpoint 目录至少包含：

```text
config.yaml
net_epoch60.pth
```

如果服务器上的数据路径不是 `config.yaml` 里的路径，先复制一份实验用 config 并把 `validate_dir` / `test_dir` 改成服务器实际路径，例如：

```yaml
validate_dir: /data/v2xset/test
test_dir: /data/v2xset/test
```

## 3. 基础 smoke test

先确认推理入口能看到量化参数：

```bash
python -m v2xvit.tools.inference --help | grep -E "quant_mode|quant_scope|print_quant"
```

检查 full scope 会选中哪些模块：

```bash
python -m v2xvit.tools.inference \
  --model_dir "${V2XVIT_CKPT}" \
  --fusion_method intermediate \
  --quant_scope full \
  --print_quant_modules
```

成功时会看到类似：

```text
[Quant] quantizable module list:
[x] pillar_vfe.pfn_layers.0.linear (Linear)
[x] backbone.blocks.0.1 (Conv2d)
...
[Quant] selected 83 / 83 modules for scope=full
```

如果 selected 数量是 0，不要继续跑实验。先检查模块名是否和 `v2xvit/tools/quantization/quantize_model.py` 里的 `SCOPE_PATTERNS` 匹配。

## 4. Scope 含义

当前 scope 是按 `model.named_modules()` 的模块名正则匹配：

| scope | 目标区域 |
| --- | --- |
| `full` | 所有 `Conv2d` 和 `Linear` |
| `backbone` | Pillar VFE、BEV backbone、shrink conv 等特征提取路径 |
| `compression` | `naive_compressor` 编码/解码卷积 |
| `stcm` | STTF/RTE/prior feed 等时空校正相关线性层 |
| `hmsa` | CAV/HGT 多智能体注意力里的 Q/K/V/out 线性层 |
| `mswin` | Pyramid window attention、window attention、split attention |
| `fusion_ffn` | fusion encoder 中 R008-R013 未覆盖的 FFN/MLP 线性层 |
| `head` | `cls_head` 和 `reg_head` 检测头 |

建议第一次跑每个 scope 前都执行一次：

```bash
python -m v2xvit.tools.inference \
  --model_dir "${V2XVIT_CKPT}" \
  --fusion_method intermediate \
  --quant_scope "${QUANT_SCOPE}" \
  --print_quant_modules
```

## 5. 完整推理命令

FP16/原始 baseline：

```bash
python -m v2xvit.tools.inference \
  --model_dir "${V2XVIT_CKPT}" \
  --fusion_method intermediate
```

W8A8 full fake quant：

```bash
python -m v2xvit.tools.inference \
  --model_dir "${V2XVIT_CKPT}" \
  --fusion_method intermediate \
  --quant_mode w8a8_fake \
  --quant_scope full
```

模块级 fragility map 示例：

```bash
for scope in backbone compression stcm hmsa mswin fusion_ffn head; do
  echo "===== quant_scope=${scope} ====="
  python -m v2xvit.tools.inference \
    --model_dir "${V2XVIT_CKPT}" \
    --fusion_method intermediate \
    --quant_mode w8a8_fake \
    --quant_scope "${scope}"
done
```

## 6. 建议保存的日志

每个 run 建议至少保存：

```text
command.txt
log.txt
quant_module_report.txt
quant_config.yaml
eval_result.txt
```

最小日志保存示例：

```bash
export RUN_DIR=/path/to/run_dir
mkdir -p "${RUN_DIR}"

cat > "${RUN_DIR}/quant_config.yaml" <<EOF
quant_mode: w8a8_fake
quant_scope: full
weight_bits: 8
activation_bits: 8
quant_scheme: symmetric_signed_int8
fake_quant_only: true
EOF

python -m v2xvit.tools.inference \
  --model_dir "${V2XVIT_CKPT}" \
  --fusion_method intermediate \
  --quant_mode w8a8_fake \
  --quant_scope full \
  2>&1 | tee "${RUN_DIR}/log.txt"

grep -nE "Quant|num_quantized|quantized_modules|skipped_conv_like" \
  "${RUN_DIR}/log.txt" > "${RUN_DIR}/quant_module_report.txt" || true
```

## 7. 常见问题

### `--help` 看不到 quant 参数

确认当前代码在 `quant-w8a8-fake` 分支，并且运行的是当前仓库：

```bash
pwd
git branch --show-current
python -c "import v2xvit; print(v2xvit.__file__)"
```

如果 `v2xvit.__file__` 指向其他安装位置，重新安装 editable 版本：

```bash
cd "${V2XVIT_ROOT}"
python setup.py develop
```

### 某个 scope 选中 0 个模块

先打印模块：

```bash
python -m v2xvit.tools.inference \
  --model_dir "${V2XVIT_CKPT}" \
  --fusion_method intermediate \
  --quant_scope "${QUANT_SCOPE}" \
  --print_quant_modules
```

然后根据输出里的真实模块名修改 `SCOPE_PATTERNS`。不要在 0 模块选中时报告 W8A8 结果。

### fake quant 推理很慢

这是预期现象。当前实现每次 forward 都执行 per-tensor fake quant，并且会从 tensor 计算 scale。它只用于模拟量化噪声，不用于测真实 INT8 latency。报告 latency 时必须注明 fake quant latency 不是 INT8 deployment latency。

### checkpoint 加载失败

fake quant 包装必须发生在 checkpoint 加载之后。如果先包装模型，state dict key 会改变，可能导致 checkpoint 对不上。当前 `inference.py` 已按正确顺序执行：

```text
create model -> load checkpoint -> apply fake quant -> model.eval()
```

### 数据路径不存在

`--print_quant_modules` 不需要 dataset，可以先用它验证 checkpoint 和模块选择。完整 AP 推理必须保证 `config.yaml` 里的 `validate_dir` / `test_dir` 指向服务器真实数据路径。

## 8. 接受标准

一次 Ubuntu 接入验证至少应满足：

1. `python -m v2xvit.tools.inference --help` 能看到 quant 参数。
2. `--print_quant_modules --quant_scope full` 能成功加载 checkpoint，并且 selected 数量大于 0。
3. `full`, `head`, `backbone`, `hmsa`, `mswin` 等目标 scope 的 selected 数量符合预期。
4. 不传 quant 参数时，原始 FP16/默认推理能正常运行。
5. 传 `--quant_mode w8a8_fake` 时日志输出 `[Quant] W8A8 fake quant report:` 和 `num_quantized`。
