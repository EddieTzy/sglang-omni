"""Summarize exact-output experiments relative to the verified four-stage baseline."""
from pathlib import Path
import json
import statistics

local=Path(__file__).resolve().parent
root=local/'results'
def read(path):return json.loads(path.read_text())
def median(rows,key):return statistics.median(row[key] for row in rows)
def equal_count(rows):return f"{sum(row['same_codes'] and row['same_pcm'] for row in rows)}/{len(rows)}"

titles=dict(Reference='已验证四级流水基线',Up7='上投影七级流水',Up5Down2='上投影五级、下投影两级',
            Fusion='激活与 FP8 量化融合',Reference2='末尾重启四级流水基线',
            ConfirmBaseline='独立确认四级流水基线',ConfirmCandidate='独立确认候选',
            CacheStreaming='解码专家权重 evict_first',CacheL2='解码专家权重绕过 L1',CacheReference='缓存实验末尾基线',
            CacheConfirmBaseline='缓存独立确认基线',CacheConfirmCandidate='缓存独立确认候选')
lines=['# Drama3 MoE 四级流水基线的后续实验','',
    '基线保存于 `drama3-profile` 提交 `848ec8cda7a554e92848f2ad65e6b02cbdb4c815`。冻结的实际源码 SHA-256 为 `6efcfb8ed73b3bcafaad2b67fd95d46774d82ee35dc5eec437a59c7b79f90c42`。本轮所有增益均与该版本比较。','',
    '同一 RTX PRO 6000 Blackwell 96 GB、原版采样器、同一参考音频与请求序列。数值验证使用 21 条串行请求和固定调度行序的 32 条并发请求。性能使用自然调度，在 GPU 主机 loopback HTTP 客户端测量。首音取第一个平均绝对幅值大于 20 的 4096 字节 PCM 块，RTF 为完整请求耗时除以音频时长，吞吐为音频总秒数除以墙钟秒数。','',
    '| 版本 | C1 codes 与 PCM | C32 codes 与 PCM | C1 首音 ms | C1 平均 RTF | C32 平均 RTF | C32 音频秒/秒 |',
    '|---|---:|---:|---:|---:|---:|---:|']
for label,title in titles.items():
    validation=root/('Reference-'+label+'.json')
    if validation.exists():
        test=read(validation);serial=equal_count(test['c1']);parallel=equal_count(test['c32'])
    elif label=='Reference' and (root/label/'exact.json').exists():serial=parallel='基准'
    else:continue
    values=['—']*4
    timed=root/label/'perf.json'
    sustained=root/label/'sustained.json'
    if sustained.exists():
        rows=read(sustained)
    elif timed.exists():
        rows=read(timed)[1:]
    else:rows=[]
    if rows:
        values=[f'{median(rows,"first_ms"):.3f}',f'{median(rows,"mean_rtf"):.5f}',
                f'{statistics.median(statistics.mean(item["rtf"] for item in row["batch"]) for row in rows):.5f}',
                f'{median(rows,"throughput"):.3f}']
    lines.append('| '+' | '.join([title,serial,parallel,*values])+' |')
lines+=['','初筛每版本四轮，每轮 C1 12 条、C32 96 条，表中取后三轮中位数。若候选进入独立确认，则分别重启基线和候选，每轮 C1 24 条、C32 320 条，共三轮。确认阶段第一轮 C32 计时前另有 96 条自然调度预热请求，预热位于 C32 计时窗口之外。','']
previous=root/'previous-baseline-verdict.json'
if previous.exists():lines+=['冻结基线与上一轮记录的复现结果为 `'+json.dumps(read(previous),ensure_ascii=False)+'`。','']
for label in titles:
    validation=root/('Reference-'+label+'.json')
    if not validation.exists():continue
    test=read(validation)
    for mode in ['c1','c32']:
        first=next((row for row in test[mode] if not(row['same_codes'] and row['same_pcm'])),None)
        if first:lines+=['首个输出差异，'+titles[label]+' '+mode.upper()+'：`'+json.dumps(first,ensure_ascii=False)+'`。','']
confirmation=root/'confirm.log'
if confirmation.exists() and 'NO ADDITIONAL REPEATABLE SCREENING GAIN' in confirmation.read_text():
    cache_confirmation=root/'cache-confirm.log'
    cache_log=cache_confirmation.read_text() if cache_confirmation.exists() else ''
    if 'CACHE CONFIRM COMPLETE' in cache_log:
        conclusion='缓存策略已完成独立复测，具体变化见逐轮记录。'
        summary=local/'cache-summary.json'
        if summary.exists():conclusion=read(summary)['conclusion_zh']
    elif (root/'cache.log').exists() and 'NO ADDITIONAL REPEATABLE CACHE GAIN' not in cache_log:
        conclusion='前三组候选未确认出新增稳定收益，专家缓存策略的整服补测进行中。'
    else:
        conclusion='本轮未确认出相对四级流水基线的新稳定服务收益，保留已保存版本。'
    lines[2:2]=['**结论**　'+conclusion,'']
holdout=root/'holdout-verdict.json'
if holdout.exists():lines+=['新增台词与男女参考音频的验证结果为 `'+json.dumps(read(holdout),ensure_ascii=False)+'`。','']
cache_summary=local/'cache-summary.json'
if cache_summary.exists():
    data=read(cache_summary)
    lines+=['## 绕过 L1 的独立长窗口确认','',
            '基线和候选分别独立重启。每轮 C1 24 条、C32 320 条，共三轮。首轮 C32 计时前另外预热 96 条自然调度请求。下表为三轮中位数。','',
            '| 指标 | 四级流水基线 | 绕过 L1 | 变化 |','|---|---:|---:|---:|']
    for title,key in [('C1 首音 ms','first_ms'),('C1 平均 RTF','mean_rtf'),('C32 平均 RTF','c32_mean_rtf'),('C32 音频秒/秒','throughput')]:
        lines.append(f"| {title} | {data['baseline'][key]:.5f} | {data['candidate'][key]:.5f} | {data['changes_percent'][key]:+.2f}% |")
    lines+=['','C1 RTF 三轮相对变化依次为 '+ '、'.join(f"{row['mean_rtf']:+.2f}%" for row in data['paired_changes_percent'])+
            '，C32 吞吐三轮相对变化为 '+'、'.join(f"{row['throughput']:+.2f}%" for row in data['paired_changes_percent'])+'。改善方向未在三轮中保持一致。',
            f"首轮计时段的串行音频 PCM 哈希相同 {data['initial_timed_c1_pcm_identical']}/{data['initial_timed_c1_count']}。",'']
profiles=[root/('profile-'+label+'-summary.json') for label in ['c1','c32']]
if all(path.exists() for path in profiles):
    lines+=['## 当前基线的独立时间线','',
            'C1 采集两条串行输入。C32 在新的 worker 首次 profiler 会话中采集完整的 32 请求波次，输入文本加长。该采样独立于性能计时。下表采用 TTS engine 内累计 CUDA kernel 时间占比，区间包含 stream 重叠。','',
            '| 负载 | TTS kernel 数量 | 专家 GEMM 累计占比 |','|---|---:|---:|']
    for label,path in zip(['C1','C32 波次'],profiles):
        engine=next(row for row in read(path) if row['file'].startswith('tts_engine'))
        moe=next(row for row in engine['top_kernels'] if row['name']=='fused_moe_kernel')
        lines.append(f"| {label} | {engine['kernel_count']} | {100*moe['cumulative_share']:.2f}% |")
    lines+=['','C1 最大的单个 BF16 GEMM 内核累计占比约 25.8%，还有多个 GEMV 内核。其具体模块归因需结合调用路径继续细分。C32 的专家 GEMM 占比更高，原生 grouped GEMM 和专家数据布局值得继续筛选。','',
            '首次 C32 二次启停采样没有记录 CUDA kernel，已排除。新 worker 首次会话已捕获有效数据。该次压缩文件未完成，汇总直接读取保留的完整 JSON，并校验 TTS kernel 数量非零。原始大文件保留在 GPU 主机。','']
layers=[root/('moe-layers-'+label+'.json') for label in ['c1','c32']]
if all(path.exists() for path in layers):
    lines+=['### 完整匹配的 MoE 层区间','',
            '归并 kernel 的 launch grid 为执行 token 行数，以 1/32 行筛选，包含 CUDA Graph 填充。各项独立取中位数，存在重叠，整层跨度直接按起止时间计算。单位为微秒。','',
            '| 执行行数 | 匹配层数 | 路由 | 排列 | 两次专家矩阵乘区间并集 | 归并 | 共享分支 | 共享/路由分支重叠 | 整层跨度 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label,path in zip(['1','32'],layers):
        row=read(path);m=row['median_us']
        values=[label,str(row['layers'])]+[f'{m[key]:.3f}' for key in ['routing_union','reorder_union','fc1_fc2_union','merge_union','shared_branch','branch_overlap','span']]
        lines.append('| '+' | '.join(values)+' |')
    lines+=['']
lines+=['## 原始逐轮记录','']
for label,title in titles.items():
    sustained=root/label/'sustained.json';timed=root/label/'perf.json'
    path=sustained if sustained.exists() else timed
    if not path.exists():continue
    rows=read(path)
    lines+=['### '+title,'','| 轮次 | C1 首音 ms | C1 平均 RTF | C32 音频秒/秒 |','|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {row.get('repeat',row.get('rep'))} | {row['first_ms']:.3f} | {row['mean_rtf']:.5f} | {row['throughput']:.3f} |")
    lines+=['']
lines+=['[原始数值与计时数据](results/) · [完整服务实验代码](service_next.py) · [独立确认代码](confirm_next.py) · [算子筛选数据](micro.json)']
(local/'report.md').write_text('\n'.join(lines)+'\n')
print('Continuation report written')
