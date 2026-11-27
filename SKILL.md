---
name: ascendc-shape-dtype-adaptation
description: 当已有 AscendC 算子需要扩展支持新的 shape、dtype 或 layout（如 K/V 维度、head 数、chunk size、序列长度、FP16/BF16/FP32、GVA/非 GVA）时使用。先做支持矩阵差异与约束盘点，再做 UB/L1/L0/workspace 资源建模，按 Host/Tiling、Cube tile、Vector UB、dtype/cast 分层改造，最后执行旧 shape 回归 + 新 shape 真实数据 + 整网验证。不适用于新算子从零开发、跨架构迁移或纯性能优化。
license: CANN-2.0
metadata:
  version: "0.1.0"
  date: "2026-11-27"
---

# AscendC 算子 Shape / Dtype 支持范围扩展

## 定位

本 skill 处理**既有 AscendC 算子接口不变、只扩展支持矩阵**的任务：

- shape：K/V 维度、head 数、chunk size、序列长度、batch、tail/varlen 组合；
- dtype：FP16 / BF16 / FP32、混合精度、gate dtype、accumulate dtype；
- layout：BNSD/BSND、transpose、非连续输入输出、stride 变化；
- 组合形态：MHA / GVA、fused / decomposed、不同 TilingKey 分支。

**不负责**：新算子从零开发、跨架构迁移、纯性能优化、仓库迁移、模型层适配。这些任务分别路由到
`ascendc-cross-gen-migration`、`ascendc-perf-optimize`、`ops-repo-migration` 或对应模板 skill。

## 核心原则

1. **先盘点约束，再改代码**：Host、Tiling、Kernel、op_api、Python wrapper 中的 shape/dtype 常量必须全部列出。
2. **先算资源，再选方案**：新 shape 的 UB/L1/L0/workspace 峰值决定是扩 tile、K-block、V-block 还是写回 GM。
3. **新路径隔离**：优先新增 TilingKey / 模板实例 / 运行时分派，旧 shape 代码路径保持行为不变。
4. **证据驱动验收**：编译通过、单算子通过、整网通过是三件不同的事；Gate 必须有实际输出证据。
5. **案例不是规则**：GDN 案例中的 block 大小、tile shape、layout 约定属于案例证据，必须按当前算子重新推导。

## 依赖技能

按需单向依赖，不复制其内容：

| Skill | 使用时机 |
|---|---|
| `ascendc-tiling-design` | 设计多核切分、UB 切分、Buffer 规划和分支覆盖 |
| `ascendc-api-best-practices` | 查询具体 API 的参数、对齐和限制 |
| `ascendc-precision-debug` / `ops-precision-standard` | 精度失败定位和混合容差判定 |
| `ascendc-performance-best-practices` / `ops-profiling` | 扩展后的性能基线与 profiling |
| `ascendc-regbase-best-practice` | 目标算子实际走 RegBase 路线时 |
| `cannbot-skill-reviewer` | 本 skill 自身提交前审查 |

## 工作流

**按顺序执行；每阶段开始先读对应 reference，完成时输出 Gate。**

| 阶段 | 必读文件 | 产出 | Gate |
|---|---|---|---|
| S0 适配合同 | `references/00-workflow.md` | 旧/新支持矩阵、接口变化清单、验收标准 | `[GATE-0] MATRIX_FROZEN` |
| S1 约束盘点 | `references/01-constraint-scan.md` | `adaptation_plan.md` 的约束映射表、文件/行号清单 | `[GATE-1] CONSTRAINT_MAP_COMPLETE` |
| S2 资源建模 | `references/02-resource-model.md` | UB/L1/L0/workspace/blockDim 峰值计算与瓶颈结论 | `[GATE-2] RESOURCE_PLAN_PASS` |
| S3 分层改造 | `references/03-host-tiling.md`、`04-cube-tile-adaptation.md`、`05-vector-ub-and-k-blocking.md`、`06-dtype-and-precision.md` | Host/Tiling、Cube、Vector、dtype/cast、workspace 改动 | `[GATE-3] BUILD=PASS` |
| S4 兼容隔离 | `references/00-workflow.md` §4 | 新 TilingKey/模板/分支、旧路径回归说明 | `[GATE-4] OLD_PATH_REGRESSION_PASS` |
| S5 精度与整网 | `references/07-validation-matrix.md` | 旧/新 shape、tail/varlen、dtype、真实 dump、e2e 报告 | `[GATE-5] PRECISION=N/N_PASS` |
| S6 归档 | `references/07-validation-matrix.md` §6 | README 支持范围、测试用例、验证报告、已知边界 | `[GATE-6] DELIVERY_READY` |

**禁止跳阶段。** 没有上一阶段 Gate，不进入下一阶段；没有实际编译/测试输出，不输出 PASS。

## 快速检查清单

开始编码前至少确认：

- [ ] 旧支持矩阵与新支持矩阵的每个维度差异都已列出；
- [ ] `tiling.cpp`、`tiling_processor.h`、`op_api`、Python wrapper 中是否存在重复约束；
- [ ] 所有 `K` / `V` / `BT` / `HV` / `HK` / `dtype` 硬编码、`static_assert`、`TilingKey` 已定位；
- [ ] `InitBuffer` 的 `BT * K * sizeof(...)`、`BUFFER_NUM`、临时 `TBuf` 已重新计算；
- [ ] Cube 的 L1/L0/L0C tile 在不同 K/V 输出宽度和 reduction 维下仍合法；
- [ ] Vector 中 `K/8`、`V/8`、`16`、`FP32_PER_REPEAT`、`BT/8` 等 stride 常量已审计；
- [ ] workspace offset/size 与 ring slot 数量已按新 shape 重算；
- [ ] 旧 shape、新 shape、tail、varlen、dtype 和整网 e2e 的用例矩阵已建立。

## 脚本工具

- `scripts/scan_shape_constraints.py`：扫描算子目录中的 shape/dtype 硬约束、`static_assert`、`InitBuffer`、`TilingKey` 和疑似重复实现，输出 Markdown/JSON 清单。
- `scripts/ub_budget_calculator.py`：按变量表和 buffer 表达式计算 UB 峰值，判断是否需要 K-block/V-block，并给出余量。

## 参考资料

- `references/00-workflow.md`：七阶段执行细则、Gate 证据要求、交付件
- `references/01-constraint-scan.md`：约束盘点方法、重复实现识别、检查表模板
- `references/02-resource-model.md`：UB/L1/L0/workspace 公式与容量判断
- `references/03-host-tiling.md`：Host/TilingKey/workspace/blockDim/varlen 适配
- `references/04-cube-tile-adaptation.md`：Cube GEMM tile 重参数化与 Catlass 注意事项
- `references/05-vector-ub-and-k-blocking.md`：UB buffer 重构、K-block、stride 行拷贝、跨 block 归约
- `references/06-dtype-and-precision.md`：dtype 分支、元素宽度、cast/rounding、混合精度风险
- `references/07-validation-matrix.md`：精度、边界、旧回归、整网与性能验证矩阵
- `references/08-antipatterns.md`：常见反模式与修复
- `templates/adaptation_plan.md`：适配计划模板
- `templates/validation_report.md`：验证报告模板
- `templates/ub_budget_spec.example.json`：UB 预算计算器输入示例
- `case-studies/gdn-k256v512.md`：GDN K=256/V=512 14 算子适配案例

## 检查点与用户确认

以下节点必须暂停并让人复核（review），不能由 agent 自我确认：

1. **S0 后**：支持矩阵、接口变化、回退方案由用户确认；
2. **S1 后**：约束映射表和重复实现清单人工复核；
3. **S2 后**：UB/L1/L0/workspace 峰值和瓶颈结论复核；
4. **S3 后**：新路径隔离方式（TilingKey/模板实例）复核；
5. **S5 后**：精度报告、整网结果和性能数据复核；
6. **写操作前**：修改公共组件、接口、构建脚本或部署环境前必须暂停确认。

## 失败处理与回退

- **Host shape 被拒绝或错误码 161xxx**：先检查 `tiling.cpp`/`tiling_processor.h` 是否还有旧约束；不要用跳过校验的方式绕过。
- **UB/L1/L0 超限**：按 `02-resource-model.md` 选择 K-block、V-block、降低 `BUFFER_NUM` 或 GM 中转；禁止只减 buffer 导致功能缺失。
- **精度失败/NaN/Inf**：按 `06-dtype-and-precision.md` 从最小 shape 开始复现，先定位第一处异常，再决定修复或回退。
- **新 shape 无法在预算内实现**：fallback 到参考实现或旧路径，并记录 blocked 原因和后续方案；不得静默删除用例或放宽阈值。
- **旧 shape 回归失败**：停止新 shape 工作，回退到旧路径，恢复旧行为后再继续。
- **整网失败但单算子通过**：检查 layout、stride、dtype、缓存二进制和 autograd 组合；必要时 retry 一次干净进程复现。
- **无法复现/无法验证**：在报告中标记 `BLOCKED`，写明缺失环境、输入或证据，不要声称 PASS。

## 安全与可信来源

- 所有 API、约束和硬件参数必须来自 CANN 官方文档、安装路径文件、AscendC 源码或用户提供的资料；禁止编造 API 或推断未验证行为。
- 参考实现必须标明来源、版本、commit 或路径；无法确认来源时标记为不可信，不得作为唯一 golden。
- 不对生产环境直接做破坏性写操作；修改共享文件、构建脚本或部署目录前先备份并取得用户确认。
- 不读取或输出密钥、token、凭据、私钥和网络凭据；日志中如出现敏感值必须脱敏。
- 默认只读扫描源码；构建、安装、运行 NPU 测试和修改文件都是显式写操作，必须有用户授权或任务授权。
- 评估第三方 skill / 代码时只做静态审查和隔离目录中的最小验证，不执行未知网络请求。

## 验证命令与证据

```bash
# 1. 扫描约束和重复实现
python3 scripts/scan_shape_constraints.py <operator-root> --format md

# 2. 计算 UB 预算
python3 scripts/ub_budget_calculator.py templates/ub_budget_spec.example.json

# 3. 语法与格式检查
python3 -m py_compile scripts/scan_shape_constraints.py scripts/ub_budget_calculator.py

# 4. 提交前 skill 门禁
python3 <cannbot-skills>/tests/lib/skill_validator.py validate-skill <skill-path>/SKILL.md
python3 <cannbot-skills>/infra/cannbot-skill-reviewer/scripts/review_skill.py <skill-path> --repo-root <cannbot-skills>
```

证据要求：构建日志、单算子测试输出、旧 shape 回归结果、真实 dump 对比、整网 e2e 日志、性能原始数据；只保留可复现的命令和结果，不保存临时 debug 输出。

## 完成条件

- 旧支持矩阵与新支持矩阵均有实现和测试证据；
- 每个受影响的 Host/Kernel 分支都有文件与行号级追溯；
- 资源计算表可复算，峰值不超过目标 SoC 限制；
- 新路径与旧路径均有独立回归，旧路径未被静默改动；
- 真实数据、tail/varlen、dtype、整网 e2e 均有结果；
- 文档支持范围、已知限制和回退方案已归档。

## 绝对不要做

| 禁止 | 应该做 |
|---|---|
| 只改 `tiling.cpp`，漏掉 `tiling_processor.h` 或反向路径 | 先跑 `scan_shape_constraints.py`，人工确认所有副本 |
| 看到 `BUFFER_NUM` 超限就只减 BUFFER_NUM | 先算完整 UB 峰值，必要时 K-block/裁剪 buffer |
| 只改 tile shape，不检查 L0C/L1/L0A/L0B 容量 | 用 `02-resource-model.md` 逐项计算并留证据 |
| 保留 `K/8`、`16`、`BT/8` 等旧 stride 常量 | 按新 K/V/BT 重算，或从 tiling 参数传入 |
| 用“编译通过”“单算子 smoke 通过”代替整网验证 | 旧/新 shape 回归 + 真实 dump + e2e + 性能 |
| 把 mssanitizer 的 0 告警当成唯一验收条件 | 结合地址范围审计、数值回归和真实数据 |
| 把 GDN 的 64/128 block、tile 或 V-block 直接套到别的算子 | 按当前算子的 shape、dtype、SoC 和资源重新推导 |
