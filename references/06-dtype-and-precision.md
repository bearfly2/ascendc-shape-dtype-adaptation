# dtype 与精度适配

## 1. dtype 支持矩阵

将 dtype 拆成四个位置分别确认：

| 位置 | 常见取值 | 影响 |
|---|---|---|
| 主输入/输出 | FP16 / BF16 | buffer 元素宽度、Cast、精度 |
| gate/beta | FP16 / BF16 / FP32 | 独立模板实例、广播方式 |
| 累加/中间 | FP32 | 是否 Cast、寄存器/UB 暂存 |
| workspace | FP16 / BF16 / FP32 | slot 字节数、读写 stride |

不要只检查输入 dtype；gate dtype 经常决定是否需要额外的 FP32 staging buffer。

## 2. 元素宽度驱动的资源变化

`sizeof(DataType)` 变化会同时影响：

- `InitBuffer` 的字节数；
- `DataCopy` 的块长和对齐；
- `Cast` 的源/目标 buffer 大小；
- workspace slot 大小；
- L1/L0 tile 的字节数；
- 32B 对齐后的实际占用。

每加一种 dtype，都要重新运行 `scripts/ub_budget_calculator.py`，不能沿用旧 dtype 的预算。

## 3. Cast 与舍入

- 明确 Cast 的 `RoundMode`（`CAST_NONE` / `CAST_RINT` 等）与目标 dtype；
- 输入 FP32、输出 FP16/BF16 时，先确认参考实现的舍入方式；
- gate 为 FP32、value 为 BF16 时，中间累加应保持 FP32，最后再 cast；
- 避免在同一 buffer 内做重叠 Cast，除非已验证硬件顺序；
- 对 NaN/Inf/over/underflow 做输入范围检查，尤其是 `exp(g)`、`exp(-g + g_last)`。

## 4. 精度阈值

按 `ops-precision-standard` 使用混合容差，不用单一 `mean_rel`：

- cosine 检查趋势/相关性；
- `max_abs` 检查离群点；
- `mean_rel` / `rmse` 检查整体误差；
- 对输出量级很小的张量（如 dg/dq）避免用绝对误差单独判定。

GDN 案例的参考阈值：cosine > 0.999、mean_rel < 0.05（不同输出单独看）。但具体算子应按 `ops-precision-standard` 和实际 dtype 重新校准。

## 5. 精度失败路由

出现 NaN/Inf 或超差：

1. 先用小 shape、单 head、单 chunk 复现；
2. 比较 CPU golden 与 NPU 的中间 stage（dq、dk、dg、dw）；
3. 检查 dtype cast、指数溢出、除以零、mask 时机；
4. 如果单算子全部通过、整网失败，检查 layout/stride/缓存/外部 fallback；
5. 不把“已知限制”当作未解释 NaN 的结论。

## 6. dtype 回归矩阵

至少覆盖：

- 旧 dtype（FP16/BF16）原用例；
- 新 dtype 小 shape；
- 新 dtype 真实 shape；
- gate dtype 与输入 dtype 不同组合；
- FP32 输入（如算子支持）；
- 极端值（最大/最小/接近 0）。
