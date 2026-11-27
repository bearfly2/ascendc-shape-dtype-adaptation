# UB / L1 / L0 / workspace 资源建模

## 1. 先确定量纲与元素宽度

```text
FP32 = 4 B
FP16 = 2 B
BF16 = 2 B
INT8 = 1 B
```

每个 buffer 的大小必须按**实际元素类型**和**实际 buffer 份数**计算：

```text
bytes = ceil(element_count * sizeof(dtype), 32B 对齐)
```

不要只按 `BT * K * sizeof(float)` 估算；同一个名字的 buffer 可能在不同 kernel 中存不同 dtype。

## 2. UB 峰值表

对每个 `TQue` / `TBuf` 列出：

| buffer | 位置/用途 | 元素数 | dtype | 份数/队列深度 | 字节数 | 生命周期 |
|---|---|---:|---|---:|---:|---|
| `inQue1` | 输入 A / cast 暂存 | `BT*K` | FP32 | `BUFFER_NUM` | ... | S1 读入到 S2 cast 完成 |
| `outQue1` | 输出 | `BT*K` | FP16/BF16 | `BUFFER_NUM` | ... | S3 写回 |
| `calcBuf1` | 归约/临时 | `BT*8` | FP32 | 1 | ... | 当前 stage |
| `maskBuf` | mask | `64*64` | FP32 | 1 | ... | 全 kernel |

总 UB：

```text
UB_total = Σ(queue_depth_i * buffer_bytes_i)
```

同时检查：

- 是否与 `GetCoreMemSize(UB)` 留出安全余量；
- 多个 buffer 生命周期是否可复用；
- `TQue` 的 `BUFFER_NUM` 是否因新 shape 从 2 降到 1，是否影响性能；
- 是否存在未计入的临时 `TBuf` 或 `LocalTensor` 子视图。

## 3. 常见缓冲策略

### 3.1 扩 tile

如果 UB/L1/L0 有足够余量，优先增大 tile，保持单次搬入/计算，减少循环和 scalar 开销。

### 3.2 K-block（K 方向分块）

当 `BT * K * sizeof(float)` 类 staging buffer 超 UB：

```text
K_BLOCK = 64 或 128（按 32B 对齐和 vector repeat 粒度选择）
K_BLOCKS = ceil(K / K_BLOCK)
```

注意：

- 输入/输出矩阵按行存储时，K-block 需要按行 stride 搬运，不能用连续 `DataCopy`；
- 行归约（如 dg）必须跨 K-block 累加；
- 每 block 的 `Cast` 输出需要独立 scratch 或安全复用，避免 source/destination 重叠；
- `BUFFER_NUM` 降低会牺牲流水，需在性能和 UB 之间权衡。

### 3.3 V-block

V 方向拆分时：

- 所有 GM offset 必须使用 `VStride`，不能假设 V-block 连续；
- `dh/dv2/dq/dk` 等输出的行 stride 按物理 V 或 K 保留；
- Cube 的 reduction 循环与 L1 tile K 维要匹配。

### 3.4 GM 中转

当 UB/L1 无法容纳且无法安全分块时，按 R14 思路将中间结果写回 GM，再读入；必须记录额外搬运量和性能代价。

## 4. L1 / L0 资源

### 4.1 L1

```text
L1A_bytes = L1_TILE_M * L1_TILE_K * sizeof(ElementA) * L1A_STAGES
L1B_bytes = L1_TILE_N * L1_TILE_K * sizeof(ElementB) * L1B_STAGES
L1_total = L1A_bytes + L1B_bytes [+ bias]
```

必须满足 `L1_total <= ArchTag::L1_SIZE`。

### 4.2 L0A / L0B

```text
L0A = L0_TILE_M * L0_TILE_K * sizeof(ElementA) * L0A_STAGES
L0B = L0_TILE_K * L0_TILE_N * sizeof(ElementB) * L0B_STAGES
```

### 4.3 L0C

```text
L0C = L1_TILE_M * L1_TILE_N * sizeof(ElementAccumulator) * L0C_STAGES
```

L0C 常常是 tile 重参数化的第一约束。若 `L1_TILE_N` 扩到 K=256，L0C 可能达到 128 KB；必须确认 SoC 的 L0C 容量和 stages。不能只看 L1。

## 5. workspace

```text
slot_bytes = HV * BT * K * sizeof(dtype)
workspace_region = ringCoreSlots * slot_bytes
total = Σ region + system_workspace
```

检查：

- `ringCoreSlots` 是否由 `min(aicCoreNum, B*numChunks)` 得出；
- varlen 时 `numChunks` 是否由 `chunk_indices` 得出；
- 每个 offset 是否按 32B/512B 对齐；
- 新 shape 下 slot 数、单 slot 字节数、total 是否同步放大；
- 是否存在复用同一 workspace 但不同 dtype 的情况。

## 6. 资源结论模板

```text
目标 SoC：910B A2
UB 上限：192 KiB
计算峰值：xxx KiB（余量 y%）
L1 峰值：xxx KiB（上限 ...）
L0C 峰值：xxx KiB（上限 ...）
workspace：xxx MiB
瓶颈：Vector UB / Cube L0C / workspace
采用方案：K-block=64 + L1TileShapeK=128x256x64
```

没有这张表和峰值计算，不允许直接进入 kernel 修改。
