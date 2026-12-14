"""Check exactness and summarize separate service runs and microbenchmarks."""
from pathlib import Path
import json, statistics
root = Path(__file__).resolve().parent
results = root/'results'
def read(file):
    return json.loads((results/file).read_text())
def med(rows, key):
    return statistics.median(r[key] for r in rows)
rows=[]
report=['# SM120 FP8 分组矩阵乘与持久化调度','',
'同一 RTX PRO 6000 Blackwell，冻结四级流水基线。镜像内 FlashInfer 0.7.4 的 group_gemm_fp8_nt_groupwise 明确拒绝 SM120 多组输入，原因是已知正确性问题。此次使用自编 Triton FP8 grouped GEMM，保留原来的专家排序、16×64×128 分块、四级流水、FP32 分块累加和 BF16 写回。仅对 32 行以内、两种目标专家权重形状使用实验实现。','',
'普通版本每个线程块计算一块输出。持久化版本按固定步长遍历有效输出分块。比较 376 和 752 两个线程块上限，按 M=32 真实输入相对于各自基线的耗时比例选择较小者。M=1 的两个投影只需要 128 和 256 个分块，两个上限都无法产生多轮复用。','',
'## 真实输入单层回放','',
'每次计时前写 256 MiB 缓冲，CUDA Event 测 15 次取中位数，包含两次投影、量化、激活和合并。','',
'| 调度 | 行数 | 基线 µs | 候选 µs | 不同元素 |','|---|---:|---:|---:|---:|']
for label in ['Grouped','Persistent','Persistent2']:
    for r in read(label+'-micro.json'):
        report.append(f"| {label} | {r['m']} | {r['base_us']:.2f} | {r['candidate_us']:.2f} | {r['count']}/{r['total']} |")
report+=['','## 完整服务','',
'各版本独立启动，固定 21 条串行和 32 条并发请求先比较逐帧 codes 和完整 PCM，固定并发还比较请求行序。另测自然调度，C1 每轮 12 条流式 PCM，首音为 GPU 本机 HTTP 客户端收到平均绝对幅值超过 20 的首个 4096 字节块。C32 每轮 96 条非流式 WAV，吞吐按音频总秒数除以墙钟时间。初筛共四轮，取后三轮中位数。','',
'| 配置 | C1 一致 | C32 一致 | C1 首音 ms | C1 RTF | C32 RTF | C32 音频秒/秒 |','|---|---:|---:|---:|---:|---:|---:|']
for label in ['GroupedBase','Grouped','Persistent','GroupedBaseEnd','GroupConfirmBaseline','GroupConfirmCandidate']:
    if not (results/label/'exact.json').exists():continue
    check=read(('Reference-' if label=='GroupedBase' else 'GroupedBase-')+label+'.json')
    assert check['c32_layout_equal']
    counts=[sum(x['same_codes'] and x['same_pcm'] for x in check[key]) for key in ['c1','c32']]
    if counts != [21,32]:
        report.append(f'| {label} | {counts[0]}/21 | {counts[1]}/32 | — | — | — | — |')
        continue
    confirmed=label.startswith('GroupConfirm')
    data=read(label+('/sustained.json' if confirmed else '/perf.json'))
    assert len(data)==(3 if confirmed else 4)
    values=[]
    for r in data:
        values.append(dict(first_ms=r['first_ms'],rtf=r['mean_rtf'],c32_rtf=statistics.mean(req['rtf'] for req in r['batch']),throughput=r['throughput']))
    rows.append(dict(label=label,rounds=values))
    timed=values if confirmed else values[1:]
    report.append(f"| {label} | 21/21 | 32/32 | {med(timed,'first_ms'):.2f} | {med(timed,'rtf'):.5f} | {med(timed,'c32_rtf'):.5f} | {med(timed,'throughput'):.3f} |")
(root/'grouped_summary.json').write_text(json.dumps(rows,indent=2))
(root/'grouped_report.md').write_text('\n'.join(report)+'\n')
print('\n'.join(report[-7:]))
assert read("group-holdout-verdict.json")==dict(equal=True,count=8)
assert read('GroupConfirmBaseline/holdout.json')==read('GroupConfirmCandidate/holdout.json')
a,b=rows[-2:]
assert b['label']=='GroupConfirmCandidate'
report+=['','## 独立确认','','各自重新启动后，固定序列为 21 条 C1、32 条固定 C32 和 8 条额外男女声样本，全部 codes 和 PCM 一致。随后三轮每轮 24 个流式 C1 请求和 320 个非流式 C32 请求，首轮 C32 计时前另预热 96 个请求。下表为持久化相对于基线的百分比变化。','',
'| 轮次 | 首音 | C1 RTF | C32 RTF | 吞吐 |','|---|---:|---:|---:|---:|']
for i,(x,y) in enumerate(zip(a['rounds'],b['rounds'])):
    report.append('| '+str(i+1)+' | '+' | '.join(f'{100*(y[k]/x[k]-1):+.2f}%' for k in x)+' |')
print(*report[-3:],sep='\\n')
report+=['','[逐轮数据](grouped_summary.json) · [算子实验](grouped_experiment.py) · [确认脚本](grouped_confirm.py)']
(root/'grouped_report.md').write_text('\n'.join(report)+'\n')
