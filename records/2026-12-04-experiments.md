# 2026-12-04 推理实验

FireRedTTS3 并发参考编码已有开放的 [#4458](https://github.com/sgl-project/sglang-omni/pull/4458)，本轮跳过合批，只补登此前测过的单参考分段门控。

- **FireRedTTS3 Base · CAM++ 分段门控** 三段真实录音的完整参考编码耗时分别降低 0.09%、5.58%、7.31%，节省约 0.04–3.74 ms。 [数据、脚本和时间线](https://github.com/EddieTzy/sglang-omni/tree/9f9188b3eeb1645cc57942ef41f1ae11cbf96785/benchmarks/fireredtts3-campp-segment-gate)
