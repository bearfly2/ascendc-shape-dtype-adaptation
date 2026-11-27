# 约束盘点和影响面分析

## 1. 扫描范围

对目标算子目录和所有被它复用的公共目录执行：

```text
op_host/op_tiling/
op_host/op_api/
op_host/*_def.cpp
op_kernel/
torch_custom/ 或 Python wrapper
tests/、examples/、README/docs/
```

同时搜索同一算子的**副本实现**：

- `*_tiling.cpp` 与 `*_tiling_processor.h` 可能各有一份 Host 约束；
- `internal/arch22/operators/...` 与 standalone operator 目录可能各有一份 kernel；
- `arch22/`、`arch35/` 等架构目录可能各有一份；
- 示例代码或 Python wrapper 可能又有 shape guard。

## 2. 必须搜索的符号

| 类别 | 搜索样例 |
|---|---|
| shape 常量 | `K == 128`、`V == 128`、`V == 256`、`K_SIZE_128`、`V_SIZE_256` |
| 断言 | `static_assert(... K ...)`、`static_assert(... N ...)`、`static_assert(... L0C ...)` |
| UB 分配 | `InitBuffer(`、`BUFFER_NUM`、`BT * K * sizeof`、`TBuf<` |
| 循环边界 | `mul0RowNum`、`FP32_PER_REPEAT`、`CEIL_DIV(...K)`、`CEIL_DIV(...V)` |
| 地址/stride | `* K`、`* V`、`K / 8`、`V / 8`、`BT / 8`、`16`、`32`、`T / BT` |
| 分支 | `TilingKey`、`TILING_KEY_IS`、`if (K ==`、`if (V ==` |
| dtype | `DTYPE_`、`DataType`、`GType`、`sizeof(DataType)`、`Cast(`、`RoundMode` |
| workspace | `wsMm`、`Offset`、`workspaceSize`、`align32` |
| 支持范围 | `README.md`、`docs/api.md`、`docs/design.md`、`tests/cases.py` |

## 3. 约束映射表模板

| 维度 | 旧约束 | 新约束 | 代码位置（文件:行） | 影响类型 | 处理策略 |
|---|---|---|---|---|---|
| K | 128 | 256 | `tiling.cpp:130`、`tiling_processor.h:229` | Host / Cube / UB | 新 TilingKey，K-block=64，L1TileShapeK N=256 |
| V | 128/256 | 512 | `tiling.cpp:134`、`dhu_vector.h:...` | Cube reduction / Vector stride | V-block + VStride |
| chunk | 64/128 | 64 only (v1) | host check | Host | 新 shape 限制，旧路径保留 |
| dtype | FP16/BF16 | +FP32 | template/op_api | buffer/cast | 独立模板实例与精度用例 |

约束映射表必须能回答三个问题：

1. 这个约束在多少处出现？
2. 每一处属于 Host、Cube、Vector、workspace 还是 dtype？
3. 如果只改其中一处，旧路径或新路径会以什么方式出错？

## 4. 重复实现识别

发现重复实现时，不要只改“当前编译命中的那份”。先确认：

- 两份是否由 CMake 分别编译到不同 SoC/路径；
- 是否有宏（如 `*_IMPL_ONLY`）导致其中一份实际被屏蔽；
- 测试和运行包加载的是哪一份（用构建产物中的源码副本或 md5 确认）。

GDN 案例中，`chunk_bwd_dqkwg_tiling.cpp` 与 `chunk_bwd_dqkwg_tiling_processor.h` 是两份独立约束来源；`chunk_gated_delta_rule_fwd` 的内部 operator 与 standalone operator 也存在多份副本。只改一份会造成“编译通过但运行仍拒绝 shape”或“单算子通过但整网不走新路径”。

## 5. 硬编码 stride 审计

Vector 代码中的以下常量通常是“旧 K/V 形状假设”：

```cpp
constexpr int32_t FP32_PER_REPEAT = 64;
WholeReduceSum(..., FP32_PER_REPEAT, real_BT, 1, 1, 16);
Brcb(..., CEIL_DIV(real_BT, 8), {1, 8});
AscendC::Mul(..., CAL_NUM_FLOAT, real_BT, {1, 1, 0, 16, 16, 1});
```

其中 `16` 往往等于 `K/8` 或 `BT/8`，`64` 是硬件 repeat 粒度。K/V/BT 变化后必须改为从 tiling 参数或常量表达式推导，禁止保留旧值。

## 6. 输出要求

输出：

1. `adaptation_plan.md` 中的约束映射表；
2. 文件/行号清单，按 Host/Cube/Vector/workspace/dtype 分类；
3. 重复实现清单与“实际编译路径”确认；
4. 待确认问题（例如某个旧分支是否仍需支持）。

没有完成本表，不得开始修改 kernel。
