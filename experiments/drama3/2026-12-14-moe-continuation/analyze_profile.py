"""Aggregate CUDA events, preferring complete plain JSON over interrupted compression."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

directory=Path(sys.argv[1])
paths=list(directory.glob('*.trace.json'))
paths.extend(path for path in directory.glob('*.trace.json.gz') if not path.with_suffix('').exists())
reports=[]
for path in paths:
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt') as file:trace=json.load(file)
    totals=Counter();calls=Counter();cpu=Counter();intervals=[]
    for event in trace['traceEvents']:
        if event.get('ph')!='X' or not event.get('dur'):continue
        if event.get('cat')=='kernel':
            totals[event['name']]+=event['dur']
            calls[event['name']]+=1
            intervals.append((event['ts'],event['ts']+event['dur']))
        elif event.get('cat')=='cuda_runtime':cpu[event['name']]+=event['dur']
    merged=[]
    for start,end in sorted(intervals):
        if merged and start<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],end)
        else:merged.append([start,end])
    total=sum(totals.values())
    report=dict(file=path.name,kernel_count=sum(calls.values()),sum_kernel_ms=total/1000,
        union_kernel_ms=sum(end-start for start,end in merged)/1000,
        gpu_span_ms=(max(end for _,end in intervals)-min(start for start,_ in intervals))/1000 if intervals else 0,
        top_kernels=[dict(name=name,count=calls[name],ms=duration/1000,cumulative_share=duration/total)
                     for name,duration in totals.most_common(15)],
        top_cuda_apis=[dict(name=name,ms=duration/1000) for name,duration in cpu.most_common(8)])
    reports.append(report)
    print(path.name,'kernel count',report['kernel_count'],flush=True)
    for row in report['top_kernels'][:8]:
        print(round(row['ms'],2),round(100*row['cumulative_share'],1),row['name'][:160],flush=True)
target=Path('/home/tzy/drama3-profile-dec13')/('torch-analysis-'+directory.name+'.json')
target.write_text(json.dumps(reports,indent=2))
print('Wrote',target,flush=True)
