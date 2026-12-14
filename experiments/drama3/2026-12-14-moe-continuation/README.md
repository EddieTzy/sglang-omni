# Drama3 MoE 后续优化

本轮以 `drama3-profile` 分支提交 `848ec8cda7a554e92848f2ad65e6b02cbdb4c815` 保存的已验证版本为基线。冻结源码 SHA-256 为 `6efcfb8ed73b3bcafaad2b67fd95d46774d82ee35dc5eec437a59c7b79f90c42`。

基线专家配置为 M/N/K=16/64/128、GROUP_SIZE_M=1、num_warps=4、num_stages=4。

## 已完成的算子筛选

使用上一轮从真实解码请求捕获的专家输入、路由和权重，对 35 组配置分别测 M=1、M=32，共 70 项。全部 BF16 专家输出逐元素一致。每组与基线交替测三次，分别记录热缓存和清理 256 MiB 缓存后的时间。

| 候选 | M=1 冷缓存耗时变化 | M=32 冷缓存耗时变化 |
|---|---:|---:|
| 上投影七级流水，下投影四级 | −4.35% | 0.00% |
| 上投影五级流水，下投影两级 | −2.22% | −0.70% |

这些是单层算子测量，完整服务首音、RTF 和吞吐仍待复测。

## 完整服务计划与当前状态

服务脚本已经准备，并通过源码转换与语法校验。顺序为冻结基线、七级上投影流水、上下投影五级/两级流水、激活与 FP8 量化融合、再次重启基线。

每个版本先跑串行 21 条和固定行序并发 32 条，逐帧比较 codes 与完整 PCM。全部一致后，运行四轮自然调度性能测试，每轮 C1 12 条、C32 96 条，单独记录首轮预热数据。冻结基线还会与上一轮已验证版本核对全部 codes、PCM 哈希和调度顺序。

GPU SSH 已恢复，完整服务 A/B/A 复测已启动。首先核对冻结基线是否复现上一轮的 codes、PCM 和调度顺序，再测试三个候选，最后重启基线。服务性能结果待验证。

- [冻结基线与上一轮指标](baseline.json)
- [冻结源码](baseline-fused_moe.py)
- [70 项原始算子测量](micro.json)
- [算子筛选脚本](micro_next.py)
- [完整服务验证与计时脚本](service_next.py)

## 后续方向

- 减少中间结果落显存，继续验证激活、量化、输入整理与归并的相邻操作融合。保持各阶段舍入和输出顺序，先检查逐元素结果，再检查 codes 与 PCM。
- 记录每层活跃专家数和各专家 token 数，以实际路由分布检查线程块数量、填充计算和流水配置。
- 尝试 SM120 原生 grouped GEMM、持久化 tile 调度和 warp-specialized 搬运计算重叠。参考 [NVIDIA CUTLASS SM120 FP8 groupwise 示例](https://github.com/NVIDIA/cutlass/blob/main/examples/87_blackwell_geforce_gemm_blockwise/87c_blackwell_geforce_fp8_bf16_grouped_gemm_groupwise.cu) 与 [Triton persistent matmul 示例](https://github.com/triton-lang/triton/blob/main/python/tutorials/09-persistent-matmul.py)。这些方向的服务收益和数值一致性待验证。
