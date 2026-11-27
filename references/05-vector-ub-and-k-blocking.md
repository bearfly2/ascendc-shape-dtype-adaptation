# Vector UB 与 K-block 适配

## 1. 先列 buffer 生命周期

按 `02-resource-model.md` 列出所有 queue/buffer。常见 UB 大户：

- inQue1 / inQue2：`BT * K * sizeof(float)`；
- outQue1：`BT * K * sizeof(DataType)`；
- 临时 scratch：`BT * 64 * sizeof(float)` 级别；
- maskBuf：`64 * 64 * sizeof(float)`；
- 归约/广播临时 buffer。

每个 buffer 要记录：

- 谁写入、谁读取、最后一次读取时间；
- 是否 ping/pong、`BUFFER_NUM`；
- 是否可被后续 stage 复用；
- 在 K-block 下对应哪个 K 区间。

## 2. K-block 数据流

对每个 `BT x K` 矩阵：

```text
for k0 in range(0, K, K_BLOCK):
    load A[:, k0:k0+K_BLOCK]  (strided rows)
    load B[:, k0:k0+K_BLOCK]  (strided rows)
    compute elementwise / reduce
    write C[:, k0:k0+K_BLOCK] (strided rows)
```

注意：

- GM 矩阵通常按整行存储，K-block 不是连续区段；必须使用 `DataCopyExtParams` 或逐行 `DataCopy`，并按 `rowStride=K` 寻址；
- workspace 的 `BT x K` ring slot 同理，不能按连续 `BT*K_BLOCK` 拷贝；
- `Mul/Add/Cast` 等 Elementwise API 的 offset 以 LocalTensor 元素计，要确保 `dst` 的 scratch 大小足够；
- 不要用同一个 buffer 作为 Cast 的 source 和 destination，除非已验证无重叠；优先独立 scratch。

## 3. 归约跨 K-block 累加

行归约（如 `dg`、`dq*q`、`dk*k`）必须按 K-block 累加：

```text
dg_partial[kblock] = row_sum(dq_block * q_block)
dg_total = Σ dg_partial
```

不要在每个 K-block 直接写最终 GM，否则后写覆盖前写。

对于逐 token 的 `dg` 最后一位置项（`dg_last`），需要在所有 K-block 完成后统一加一次，避免重复加。

## 4. 硬编码 stride/常量审计

重点搜索：

```text
FP32_PER_REPEAT = 64
WholeReduceSum(..., 1, 1, 16)
Brcb(..., CEIL_DIV(real_BT, 8), {1, 8})
{1, 1, 0, 16, 16, 1}
BT / 8
K / 8
V / 8
```

替换原则：

- repeat stride 使用 `K_BLOCK / 8` 或 `V / 8` 推导；
- `Brcb` 的 8 是硬件固定值，但源/目标 row stride 不是固定值；
- `WholeReduceSum` 的 `mask` 是当前 block 的列数，不是旧 K；
- 所有 magic number 必须能由 named constant 表达，并在 tiling 中可推导。

## 5. tail / varlen

- `real_BT < BT` 时，所有 buffer 仍按 `BT` 分配，但只处理 `real_BT` 行；
- K-block 的加载按 `real_BT` 行，不能按 `BT` 行读入有效区外的数据；
- varlen 模式下 `bos/eos` 来自 `cu_seqlens + chunk_indices`，不要假设 `bIdx` 或全局 T 连续；
- GVA 模式下 `hk = hv / (HV / HK)`，`q/k` 用 HK 偏移，`v/g/h/dh` 用 HV 偏移；
- 尾块最后一行加 `dg_last` 的 mask 要按 `real_BT` 计算。

## 6. Vector 改造检查表

- [ ] `InitBuffer` 的字节数按新 `K_BLOCK`/`V`/dtype 计算；
- [ ] `BUFFER_NUM` 是否仍能给流水留出空间；
- [ ] `AllocTensor` / `DeQue` / `FreeTensor` 生命周期闭环；
- [ ] `Cast` 的 source/destination 不重叠；
- [ ] 所有 `DataCopy` 的行 stride 正确；
- [ ] 所有归约跨 K-block 累加；
- [ ] tail/varlen 的 `real_BT` 使用一致；
- [ ] 旧 path 的 `K=128` 分支未改变。
