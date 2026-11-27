# Host / Tiling 适配

## 1. 支持矩阵与错误路径

Host 必须：

1. 在唯一的 shape/dtype 校验入口检查新组合；
2. 对不支持的组合返回明确错误，不允许“放进去后 kernel 乱算”；
3. 保持旧组合行为不变；
4. 如果新组合依赖附加约束（例如 `HV == HK`、`chunkSize == 64`），显式写入校验与错误信息。

检查项：

- `op_host/op_tiling/*_tiling.cpp`
- `op_host/op_tiling/*_tiling_processor.h`
- `op_host/op_api/aclnn_*.cpp`
- `*_def.cpp` / schema / infer shape
- Python wrapper / ctypes / shape guard
- README / docs 支持范围

**同一约束出现两次时必须同时改**；如果其中一份只用于测试或另一种调用路径，记录原因。

## 2. TilingKey 与模板分派

优先方案：**为新增 shape 组合增加 TilingKey 或显式模板实例**，旧路径保持原实现。

示例：

```cpp
// K=128/V=128|256 -> 原 TilingKey 1
// K=256/V=512      -> 新增 TilingKey 2
context->SetTilingKey(isK256 ? 2 : 1);
```

Kernel 入口：

```cpp
if (TILING_KEY_IS(1)) { /* old path */ }
else if (TILING_KEY_IS(2)) { /* new path */ }
```

如果模板数量过多，可用运行时 `if (K == 256)` 在同一个 kernel 内选择不同 BlockMmad 类型；但要确保：

- 两套模板都被实际编译和测试；
- 旧 path 的 `L1TileShape/L0TileShape` 不变；
- 新 path 的 `MatmulKernel` 参数构造完整；
- 不会因运行时分支导致 UB/L1 资源被两套同时占用。

## 3. TilingData 字段

新增 shape 需要的字段（如 `K_BLOCK`、`V_BLOCK`、`mul0RowNum`、`kBlockCount`、`vBlockCount`）优先加入 TilingData，而不是在 kernel 内硬编码。

注意：

- TilingData 结构体在 aclnn 与 torch-mode 的 plain struct 镜像必须保持字段顺序和类型一致；
- 新字段默认值必须让旧路径行为不变；
- 所有 offset 字段要说明含义（元素 offset 或 byte offset）。

## 4. workspace

按 `02-resource-model.md` 计算。Host 必须同步更新：

- `workspaces[0]` 总大小；
- 各 `ws*Offset`；
- `blockDim` / `SetScheduleMode`；
- varlen 分支的 `numChunks` 与 slot 数。

常见错误：

- 只改 `sharedBtxKSize`，忘了 `wsMm4Offset/wsMm6Offset/wsMm5Offset/wsMm7Offset`；
- 只改固定长度分支，varlen 仍使用旧 `numChunks`；
- 新 shape 的 `ringCoreSlots` 超过实际核数；
- workspace 对齐不足导致 DataCopy 越界。

## 5. blockDim 与任务映射

- `blockDim = min(aicCoreNum, B*numChunks)`（或等价任务数）；
- 新 shape 改变 `B` 或 `numChunks` 时重新检查尾块负载；
- GVA 场景确认 `HV/HK` 映射，不能把 `HV` 当作 q/k head 数；
- varlen 只支持 `B=1` 时显式校验。

## 6. Host 回归

至少验证：

- 旧 shape 的 TilingKey 和 workspace 大小不变；
- 新 shape 的 TilingKey 命中唯一分支；
- 不支持 shape 返回错误而不是崩溃；
- 新 shape 的 `blockDim`、`workspaceSize` 和实际 kernel 参数匹配。
