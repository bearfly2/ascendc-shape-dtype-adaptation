# 验证矩阵与交付证据

## 1. 用例矩阵

| 维度 | 最低覆盖 |
|---|---|
| 旧支持矩阵 | dtype、K/V、chunk、fixed/varlen 的代表用例全部回归 |
| 新 shape 小规模 | B=1/2、小 T、单 head、能快速跑 CPU golden |
| 新 shape 真实规模 | 现网/目标模型的 per-rank shape、目标 dtype |
| tail | `T % chunk != 0`，最后 chunk 长度非 64/128 |
| varlen | 多序列 `cu_seqlens` + `chunk_indices`，包括短序列 |
| dtype | 旧 dtype + 新 dtype + gate dtype 组合 |
| layout | 连续/非连续、head-first/seq-first、transpose |
| 整网 | 至少 2 step，loss 有限、无 NaN、退出码 0、无 OOM |
| 性能 | 同口径单算子 + 整网（若任务有性能目标） |

## 2. 参考实现

优先级：

1. CPU FP64/FP32 golden（独立实现，非直接调用被测 kernel）；
2. GPU/原始 Triton 参考实现；
3. 现有可靠路径的 dump 重放；
4. 现网真实输入 dump（最贴近实际分布）。

比较时同时报告：

- `max_abs`
- `mean_abs`
- `mean_rel`
- `rmse`
- `cosine`
- 参考值的 `absmean`（判断相对误差是否有意义）

## 3. 单算子验证流程

1. 小 shape、固定 seed，跑 CPU golden；
2. 跑 AscendC，比较每个输出；
3. 逐个启用/禁用 stage（可用 debug 开关或中间 dump），定位第一处异常；
4. 真实 shape；
5. tail/varlen；
6. dtype 扩展组合；
7. 旧 shape 回归。

## 4. 整网验证

- 用真实模型配置和训练入口，不要只看单算子；
- 记录 step1/step2 loss、grad-norm、OOM、退出码；
- 与同配置 baseline 对比；
- 若整网失败但单算子全部通过，检查：
  - layout transpose/contiguous；
  - 输入 stride/offset；
  - 外部 fallback 的缓存二进制；
  - autograd 返回值/梯度传播；
  - 设备内存踩踏或 workspace 复用。

## 5. mssanitizer / 内存检测

- 0 条告警不是唯一验收标准；
- 先确认告警地址是否在已分配 workspace 内；
- 结合 `--op_debug_config ccec_g` 的调用栈和数值回归判断是否为 DFX 误报；
- 若报告 OOB，必须给出地址范围审计和最小复现。

## 6. 交付证据清单

- [ ] 适配计划（`templates/adaptation_plan.md`）
- [ ] 约束映射表（文件:行）
- [ ] 资源峰值计算表
- [ ] 构建日志
- [ ] 旧 shape 回归结果
- [ ] 新 shape 小/真实/tail/varlen 结果
- [ ] dtype 组合结果
- [ ] CPU golden 与 NPU 对比数据
- [ ] 整网 e2e 日志/退出码
- [ ] 性能数据（若适用）
- [ ] README/docs 支持范围更新
- [ ] 已知限制与回退方案
