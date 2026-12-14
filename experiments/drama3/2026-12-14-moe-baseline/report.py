"""Generate an evidence-linked MoE memory experiment report."""
from pathlib import Path
import json
import statistics

local=Path(__file__).resolve().parent
root=local/'results'
def read(path):return json.loads(path.read_text())
def exact(rows):return f"{sum(r['same_codes'] and r['same_pcm'] for r in rows)}/{len(rows)}"
def median(rows,key):return statistics.median(r[key] for r in rows)

lines=['# Drama3 单卡 MoE 专家计算与访存实验', '',
       'GPU 为 NVIDIA RTX PRO 6000 Blackwell 96 GB，TP=EP=1。保留原版采样器、模型权重、参考音频及请求顺序。先检查同配置自校验，再逐元素验证 MoE 输出，最后在完整服务上比较逐帧 codes 与完整 PCM。', '',
       '数值验证包含 21 条串行请求与固定行序的 32 条并发请求。性能另用自然调度测量。C1 首音为 GPU 主机 loopback HTTP 客户端收到首个平均绝对幅值大于 20 的 4096 字节 PCM 块，RTF 为完整请求时间除以音频时长。C32 吞吐为音频总秒数除以整轮墙钟秒数。', '',
       '## 完整服务', '',
       '| 配置 | C1 codes 与 PCM | C32 codes 与 PCM | C1 首音 ms | C1 RTF | C32 音频秒/秒 |',
       '|---|---:|---:|---:|---:|---:|']
summary=local/'summary.json'
if summary.exists():
    result=read(summary);delta=result['changes']
    lines[2:2]=[f"本轮入选 MoE 小分块与四级流水配置。独立重启后的长窗口中，C1 RTF 变化 {delta['c1_rtf_percent']:+.2f}%，C32 吞吐变化 {delta['c32_throughput_percent']:+.2f}%。[已验证的补丁](drama3-moe-sm120.patch) 可应用到 SGLang 源码根目录。", '',
                 '| 参数 | 原版 | 入选配置 |', '|---|---:|---:|',
                 '| M / N / K 分块 | 64 / 128 / 128 | 16 / 64 / 128 |',
                 '| GROUP_SIZE_M | 32 | 1 |', '| num_warps | 4 | 4 |', '| num_stages | 3 | 4 |', '',
                 '配置作用于不超过 32 行、256 个专家、2048 隐藏维、512 专家中间维的 FP8 block-128 MoE。K 分块沿用 128，改变线程块划分、排列和访存流水。N 方向线程块数增加，M 方向填充计算减少。这些因素共同改善小批量下的执行效率，单项贡献仍需进一步消融实验。', '']
chosen=read(root/'shortlist.json') if (root/'shortlist.json').exists() else []
for label in ['A','B1','B2','A2','ConfirmA','ConfirmB']:
    if not (root/label/'exact.json').exists():continue
    validation=root/('A-'+label+'.json')
    if validation.exists():
        test=read(validation);serial=exact(test['c1']);batch=exact(test['c32'])
    elif label=='A':serial='原版';batch='原版'
    else:serial='待比较';batch='待比较'
    perf=root/label/'perf.json';sustained=root/label/'sustained.json'
    values=['—']*3
    if sustained.exists():
        data=read(sustained);values=[f'{median(data,k):.5f}' for k in ['first_ms','mean_rtf','throughput']]
    elif perf.exists():
        data=read(perf)[1:];values=[f'{median(data,k):.5f}' for k in ['first_ms','mean_rtf','throughput']]
    caption={'A':'原版首次启动','A2':'原版再次启动','B1':'小分块、四级流水','B2':'TMA 上投影、独立下投影配置','ConfirmA':'独立确认原版','ConfirmB':'独立确认优化版'}[label]
    lines.append('| '+' | '.join([caption,serial,batch,*values])+' |')
lines+=['', 'A 与 A2 为两次独立启动的原版。初筛每配置运行四轮，每轮 C1 12 条、C32 96 条，表内取后三轮中位数。Confirm 为重新启动的确认测试，每轮 C1 24 条、C32 连续 320 条，共三轮。固定 C32 还要求每个调度步的请求行序一致。', '']
if (root/'holdout-verdict.json').exists():
    verdict=read(root/'holdout-verdict.json')
    lines += [f"另外 {verdict['count']} 组新台词与男女参考音频的逐位校验：{verdict['equal']}。", '']
if all((root/label/'sustained.json').exists() for label in ['ConfirmA','ConfirmB']):
    lines += ['## 重启后的连续负载确认', '',
              '| 配置 | 轮次 | C1 首音 ms | C1 平均 RTF | C32 平均 RTF | C32 音频秒/秒 | GPU 频率与温度、电功率 |',
              '|---|---:|---:|---:|---:|---:|---|']
    totals=[]
    for label in ['ConfirmA','ConfirmB']:
        data=read(root/label/'sustained.json')
        for row in data:
            lines.append(f"| {label} | {row['repeat']} | {row['first_ms']:.2f} | {row['mean_rtf']:.5f} | {row['c32_mean_rtf']:.5f} | {row['throughput']:.3f} | {row['telemetry']} |")
        total_audio=sum(sum(req['audio_s'] for req in row['batch']) for row in data)
        wall=sum(row['wall_s'] for row in data)
        totals += ['',f'{label} 全部连续窗口的音频总时长 / 墙钟总时长为 {total_audio:.3f} / {wall:.3f} = {total_audio/wall:.3f} 音频秒/秒。', '']
    lines += totals
    before,after=[read(root/label/'sustained.json') for label in ['ConfirmA','ConfirmB']]
    timed=sum(x['hash']==y['hash'] for x,y in zip(before[0]['stream'],after[0]['stream']))
    lines += [f'首轮计时段的串行音频 PCM 哈希一致 {timed}/24。', '']

if (root/'micro.json').exists():
    rows=read(root/'micro.json')
    lines+=['## 真实输入下的算子筛选', '',
            'MoE 输入、路由和权重从真实请求解码时的第一层保存。输入复制操作进入 CUDA Graph，请求返回后再保存张量。冷缓存测试在每次计时前写入 256 MiB 缓冲区，清理操作位于计时窗口外。每个候选与原版交替测三组，额外记录热缓存结果。', '',
            '| 方式 | M | BF16 输出逐元素一致 | 冷缓存候选/原版 | 热缓存候选/原版 | 错误 |',
            '|---|---:|---|---:|---:|---|']
    for row in rows:
        cold=f"{row['cold_ratio']:.4f}" if 'cold_ratio' in row else '—'
        hot=f"{row['hot_ratio']:.4f}" if 'hot_ratio' in row else '—'
        lines.append('| '+' | '.join([row['choice']['name'],str(row['m']),str(row.get('equal','—')),cold,hot,row.get('error','').replace('|','/')])+' |')
lines+=['', '## 实验修正与判定范围', '',
        '早期采集曾包含启动预热输入，相关结果以 warmup 前缀归档。另一轮在读取参考输出前遗漏图回放，原版自校验失败，相关结果以 invalid-reference 前缀归档。这两组结果已从入选和服务结论中排除。后续增加了非零有限输入检查、路由分布记录以及原版图回放自校验。', '',
        '逐位一致结论覆盖实际测试输入和固定的执行顺序。普通动态 C32 的请求调度顺序会影响随机数分配，性能压测与固定行序的数值验证分别执行。', '',
        '[原始结果与每轮计时](results/) · [真实输入采集](capture.py) · [算子测试](micro.py) · [服务验证](service.py) · [独立确认](confirm.py)']
if (root/'metadata-error-holdout-verdict.json').exists():
    lines += ['', '扩展样本第一次比较时，内存中的 shape 使用元组，保存后使用列表，触发了元数据比较失败。重新读取两边记录后，八组 shape、dtype、codes 哈希和 PCM 哈希均一致。修正容器类型后，候选又独立重启，重做完整校验与长窗口计时。']
(local/'report.md').write_text('\n'.join(lines)+'\n')
print('Report written')
