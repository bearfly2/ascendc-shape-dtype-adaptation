# Cube / GEMM tile 适配

## 1. 先建立 GEMM 语义映射

对每个矩阵乘列出：

```text
C[M, N] = A[M, K_red] @ B[K_red, N]
```

- `M`：实际行数（BT 或 chunk 长度）
- `N`：输出宽度（通常为 K 或 BT）
- `K_red`：reduction 维（通常为 V、BT 或 K）
- A/B 的物理 layout：RowMajor / ColumnMajor / transpose
- 累加类型与输出类型

把 7 个或更多 GEMM 按 `(M, N, K_red, layout, dtype)` 列成表，不要只看其中一个。

## 2. 输出宽度与 reduction 维分开选 tile

常见错误：只按 M 方向选 tile，忽略：

- N = K 时，K 从 128 变 256，原 `L1_TILE_N=128` 需要两次 N 循环或改成 256；
- K_red = V 时，V 从 256 变 512，原 `L1_TILE_K=256` 需要两次 K 循环；
- L0C 容量由 `L1_TILE_M * L1_TILE_N * sizeof(accum)` 决定，N 变大可能直接把 L0C 打满。

GDN `chunk_bwd_dqkwg` 的 K=256/V=512 案例中：

```text
Part1/4/5/6/7 输出 N=K=256，reduction K=V=512 或 BT
Part2/3       输出 N=BT，reduction K=K=256 或 V=512
```

采用：

```cpp
using L1TileShape  = Shape<_128, _128, _256>; // old Part2/3
using L0TileShape  = Shape<_128, _128, _128>;
using L1TileShapeK = Shape<_128, _256, _64>;  // new Part1/4/5/6/7
using L0TileShapeK = Shape<_128, _256, _64>;
```

其中 K tile 降到 64，使 128x256 FP32 L0C tile 仍在容量内；V=512 reduction 由 BlockMmad 的 kL1Loop 循环覆盖。

**这是案例参数，不是通用答案。** 其他算子的 M/N/K 和 L0C 预算不同，必须重新推导。

## 3. Catlass BlockMmad 检查

使用 `Catlass::Gemm::Block::BlockMmadTla` 时检查：

- `L1_TILE_M == L0_TILE_M`、`L1_TILE_N == L0_TILE_N` 的 static_assert；
- `L0_TILE_K <= L1_TILE_K`；
- `L1A_TILE_SIZE * L1A_STAGES + L1B_TILE_SIZE * L1B_STAGES <= ArchTag::L1_SIZE`；
- `L0A_TILE_SIZE * L0A_STAGES <= ArchTag::L0A_SIZE`；
- `L0B_TILE_SIZE * L0B_STAGES <= ArchTag::L0B_SIZE`；
- `L0C_TILE_SIZE * L0C_STAGES <= ArchTag::L0C_SIZE`；
- `BlockMmadTla::operator()` 的 `kL1Loop`、`nL0Loop`、`mL0Loop` 是否覆盖 actualShape；
- `GetTile` 的坐标和 shape 是否按真实 M/N/K 传入。

## 4. Layout 与 transpose

- 确认 `LayoutRowMajor` / `LayoutColumnMajor` 的物理含义；
- `h^T`、`v^T`、`dh^T`、`ds^T` 的 transpose 是通过 layout tag 还是显式 transpose 实现；
- 切换 K/V 后，stride 是否仍指向正确的 leading dimension；
- 非连续输入是否需要先 `Contiguous`，以及这会带来多少 GM 带宽和额外临时内存。

## 5. 新旧路径隔离

推荐做法：

1. 保留旧 `BlockMmadPart*` 类型和旧 `MatmulKernel`；
2. 为需要改 tile 的 Part 定义 `BlockMmadPart*K256`；
3. 组装新的 `MatmulKernelTiledK256`；
4. 在 `Process()` 中按 K 值选择 kernel，旧 kernel 完全不变；
5. 编译产物中确认新 kernel 实例确实存在（查看 `.o`/json 或编译日志）。

不要直接修改共享 tile alias 而导致旧 shape 的 kernel 二进制和精度发生变化；如果必须修改，必须重跑旧 shape 全量回归。

## 6. Cube 排查信号

| 现象 | 优先检查 |
|---|---|
| `dw` 对、`dq/dk` 错 | 输出 N 方向 tile，Part4/5/6/7 的 N=K |
| `dk` 对、`dq` 错 | Part4 vs Part5 的 layout/transpose 差异 |
| V 分块后部分行错位 | GM offset/stride 是否使用 `VStride` |
| L0C overflow / 编译报错 | `L1_TILE_N` 是否过大、L0C stages |
| 结果只有前 128 列正确 | N=K 只跑了一个 tile，`nL0Loop`/tile shape 未覆盖 |
