from pathlib import Path
from statistics import median
import json
root=Path(__file__).resolve().parent/'matrix148'
def read(label,name):
    return json.loads((root/label/name).read_text())
assert (root/'Base/layout.log').read_bytes()==(root/'Persistent/layout.log').read_bytes()
samples=read('Base','matrix-exact.json')
assert samples==read('Persistent','matrix-exact.json')
table=['# Drama3 单卡 C1、C4、C8 同口径复测','','基线采用四级流水。持久化版使用 376 个线程块上限。各自独立启动一次，按相同顺序提交四条中英文文本及相同参考音频。每轮每种模式 C1 12 条、C4 24 条、C8 48 条。第一轮预热，后三轮分别取中位数，奇偶轮交换测试顺序。C 表示客户端最大并发。','',
'计时位于 GPU 本机 HTTP 客户端。流式首音是收齐首个平均绝对幅值大于 20 的 4096 字节块。完整响应取每轮逐请求耗时中位数。RTF 先按单请求计算再取每轮均值。吞吐为生成音频总秒数除以该轮墙钟秒数。','',
'固定调度校验与自然并发计时分开执行。两版各模式逐请求比对 codes 形状、类型、完整 codes 和 PCM 字节的 SHA-256，并核对调度行序。各模式的随机数分配可能不同，跨模式没有逐条对齐生成长度。','',
'| 模式 | 版本 | 一致数 | 首音 ms | 整段 ms | 平均 RTF | 音频秒/秒 |',
'|---|---|---:|---:|---:|---:|---:|']
for mode in ['C1-PCM','C4-PCM','C8-PCM','C1-WAV','C4-WAV','C8-WAV']:
    for name in ['Base','Persistent']:
        data=read(name,'matrix-perf.json')
        assert len(data)==4
        rows=[r[mode] for r in data[1:]]
        def metric(k):return median(row[k] for row in rows)
        first=f"{metric('first_ms'):.2f}" if mode.endswith('PCM') else '—'
        table.append(f"| {mode} | {name} | {len(samples[mode])} | {first} | {metric('complete_ms'):.1f} | {metric('rtf'):.5f} | {metric('throughput'):.3f} |")
print('\n'.join(table[-12:]))
(root/'README.md').write_text('\n'.join(table)+'\n')
