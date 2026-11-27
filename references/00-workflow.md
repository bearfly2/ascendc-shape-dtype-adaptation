# 适配工作流与 Gate 细则

## 1. 适用任务

本流程用于**既有 AscendC 算子接口不变、扩展支持矩阵**。开始前先确认：

- 对外接口（函数签名、参数顺序、返回值、aclnn/Python wrapper）是否不变；
- 变化是否只涉及 shape/dtype/layout/支持范围；
- 是否有可运行的 CPU/GPU golden 或现网 dump；
- 目标 SoC、CANN/torch_npu 版本、目标算子源码版本。

若接口或数学语义变化，先回到接口确认阶段；若纯性能目标，转 `ascendc-perf-optimize`。

## 2. S0：适配合同冻结

产出 `templates/adaptation_plan.md` 的以下内容：

1. 旧支持矩阵：SoC、dtype、layout、K/V、head 关系、chunk、fixed/varlen；
2. 新支持矩阵：逐项列出新增组合，不在矩阵内的组合保持不支持；
3. 接口差异：应为空；若非空，列出变更并回到接口确认；
4. 数值语义：确认新 shape 下数学公式、归约轴、mask、tail 语义不变；
5. 验收口径：目标 shape、参考实现、精度阈值、性能口径、必须回归的旧用例；
6. 回退策略：新路径失败时如何回到旧路径/外部实现。

Gate：`[GATE-0] MATRIX_FROZEN`，必须附旧/新矩阵和接口差异清单。

## 3. S1：约束盘点

按 `01-constraint-scan.md` 执行。至少覆盖：

- `op_host/op_tiling/**`，包括 `*_tiling.cpp` 和 `*_tiling_processor.h` 等重复实现；
- `op_kernel/**`，包括主 kernel、子算子副本、arch 特化副本；
- `op_api`、aclnn 接口、def/schema、Python wrapper、ctypes；
- README、docs、tests 中的支持范围声明；
- 所有 `K`/`V`/`BT`/`HV`/`HK`/dtype/layout 相关的常量、断言、`TilingKey`。

产出：约束映射表、文件/行号清单、重复实现清单、待确认问题。

Gate：`[GATE-1] CONSTRAINT_MAP_COMPLETE`，附脚本输出和人工确认记录。

## 4. S2：资源建模

按 `02-resource-model.md` 计算：

- UB：所有 `TQue`/`TBuf` 按元素宽度、buffer 数、ping/pong、对齐后求和；
- L1：L1A/L1B/L1Bias 的 `tile × stages` 总量；
- L0A/L0B/L0C：tile 和 stages；特别检查 L0C 的 `M × N × sizeof(accum)`；
- workspace：slot 数、每 slot 字节数、offset/alignment、总大小；
- blockDim、每核任务数、tail 负载。

产出：资源峰值表、瓶颈结论、候选方案（扩 tile / K-block / V-block / GM 中转 / 新 TilingKey）。

Gate：`[GATE-2] RESOURCE_PLAN_PASS`，附计算过程和峰值 < 硬件上限的证据。

## 5. S3–S4：分层改造与隔离

按固定顺序改：

1. Host/Tiling：支持矩阵、TilingKey、workspace、blockDim（`03-host-tiling.md`）；
2. Cube：M/N/K 映射、L1/L0/L0C tile、layout/transpose（`04-cube-tile-adaptation.md`）；
3. Vector：UB buffer、K-block、stride 拷贝、跨 block 归约（`05-vector-ub-and-k-blocking.md`）；
4. dtype/cast：元素宽度、accumulate dtype、rounding（`06-dtype-and-precision.md`）；
5. 新旧路径隔离：新 TilingKey 或显式模板实例；旧路径不改语义。

Gate：`[GATE-3] BUILD=PASS`（实际构建日志）和 `[GATE-4] OLD_PATH_REGRESSION_PASS`（旧 shape 实际运行结果）。

## 6. S5：精度、整网与性能

按 `07-validation-matrix.md` 执行。最低要求：

- 旧支持矩阵代表用例：全部通过；
- 新 shape：小 shape、真实 shape、tail、varlen、目标 dtype；
- 与 CPU golden / 参考实现的数值比较；
- 真实 dump 或现网输入重放；
- 整网 e2e：有限 loss、无 NaN/OOM、退出码 0；
- 性能：同口径基线、单算子耗时、整网收益（若任务有性能目标）。

Gate：`[GATE-5] PRECISION=N/N_PASS`，只允许全部用例通过时输出 PASS；否则输出 `PRECISION=N/M_PASS BLOCKED` 并进入精度定位。

## 7. S6：归档

- 更新算子 README/docs 的支持范围、已知限制、回退方式；
- 保留可复现测试命令、输入生成方法、精度阈值；
- 将临时调试开关与生产代码分离；
- 删除过期的开发期记录或归档到 case study；
- 输出 `templates/validation_report.md`，包含文件/行号追溯、测试结果、性能数据。

Gate：`[GATE-6] DELIVERY_READY`。

## 8. 失败与回退规则

- 任一 Gate 无实际证据 → 保持 `BLOCKED`，不得用“已完成”代替。
- 新路径精度失败 → 先小 shape/单 stage 定界，再决定修复或回退；回退时旧路径必须仍可用。
- 资源超限 → 先按 `02-resource-model.md` 选择 K-block/V-block/GM 中转，不要盲目减 buffer 导致功能缺失。
- 整网失败但单算子通过 → 检查 layout、stride、输入 dtype、设备缓存、外部 fallback 二进制。
