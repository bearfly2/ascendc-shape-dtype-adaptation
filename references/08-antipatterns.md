# 反模式、症状与修复

| 反模式 | 典型症状 | 根因 | 修复 |
|---|---|---|---|
| 只改一份 Host 约束 | 单算子 CLI 能跑，整网仍报 shape 不支持 | `tiling.cpp` 与 `tiling_processor.h` 各有一份校验 | 搜索所有 `K ==`/`V ==`，两份同步修改并回归两条调用链 |
| 只减 `BUFFER_NUM` | 编译/初始化过了，但 dq/dk 局部错误 | `BT*K` 元素布局和 stride 假设未变，buffer 只是变小 | 先做 UB 峰值表，再决定 K-block/V-block；不要只压队列深度 |
| 保留旧 `K/8`/`16` 常量 | 部分列正确、部分列错位，cosine 下降 | Vector repeat stride 仍按 K=128 计算 | 用 `K_BLOCK/8`/`V/8` 推导并补 tail 测试 |
| 把 L1 tile N 扩到 K 却不看 L0C | 编译报 L0C 越界，或运行结果只覆盖一部分 N | `L0C = M*N*sizeof(accum)` 超容量 | 拆分 N tile，或降低 K tile/stages，参考 `04-cube-tile-adaptation.md` |
| V 分块后用连续地址 | 某些 V block 结果错位 | GM 行 stride 仍按连续 128/256 处理 | 引入 `VStride`，所有 GM offset/拷贝按物理 stride |
| 新 path 直接改旧 tile alias | 旧 shape 精度/性能变化 | 共享模板实例被新参数污染 | 新增 `*K256` 类型和 `MatmulKernelTiledK256`，旧实例不动 |
| 用单算子通过代替整网 | 单算子全部 PASS，e2e step2 NaN | autograd/layout/缓存/输入分布问题 | 真实 dump 重放 + 整网 2-step + loss 对比 |
| 把 mssanitizer 0 告警当验收门槛 | 大量误报，阻塞进度 | DFX 对大 tensor/workspace 的边界标注误报 | 地址范围审计 + 数值回归；记录误报证据 |
| 直接套 GDN 的 64/128 block | 资源超限或性能骤降 | GDN 参数来自其 UB/L0C/数据流 | 按当前算子重新推导 tile/block，不复制参数 |
| 临时 debug 开关混入生产 | 下次运行行为不一致 | 调试代码未清理 | 提交前隔离 `FLA_DEBUG_*` 等开关，必要时改为正式配置 |
