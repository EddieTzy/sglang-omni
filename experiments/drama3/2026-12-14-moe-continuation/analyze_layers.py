"""Measure complete MoE motifs without double-counting overlapping kernels."""
import collections
import gzip
import json
import statistics
import sys

def union(intervals):
    merged=[]
    for a,b in sorted(intervals):
        if merged and a<=merged[-1][1]:
            merged[-1][1]=max(merged[-1][1],b)
        else:merged.append([a,b])
    return sum(b-a for a,b in merged)

def op(name):
    for pattern,label in [('splitKreduce','splitk'),('count_and_sort_expert_tokens','sort_ids'),('route_warp','top8'),('softmax_topk','top8'),('topkGating','top8'),('moe_align','align'),('group_quant','quant'),('fused_moe_kernel','gemm'),('act_and_mul','silu'),('moe_sum_reduce','reduce'),('gate_sigmoid_mul_add','join'),('gemvx','linear'),('cutlass','linear'),('gemm','linear'),('memcpy','copy')]:
        if pattern.lower() in name.lower():return label
    return 'other'
opener = gzip.open if sys.argv[1].endswith('.gz') else open
with opener(sys.argv[1],'rt') as f:events=json.load(f)['traceEvents']
kernels=sorted([r for r in events if r.get('cat')=='kernel' and r.get('dur')],key=lambda r:r['ts'])
streams=collections.defaultdict(list)
for r in kernels:
    r['op']=op(r['name']);streams[r['args']['stream']].append(r)
local_index={id(r):i for rows in streams.values() for i,r in enumerate(rows)}
all_index={id(r):i for i,r in enumerate(kernels)}
measures=collections.defaultdict(list); skipped=collections.Counter(); examples=[]
for end in kernels:
    if end['op']!='join':continue
    if end.get('args',{}).get('grid',[0])[0] != int(sys.argv[2]):continue
    pos=all_index[id(end)]
    nearby=kernels[max(0,pos-28):pos]
    ends=[r for r in nearby if r['op']=='reduce']
    if not ends:continue
    red=ends[-1]; route_stream=red['args']['stream']; main=end['args']['stream']
    j=local_index[id(red)]; batch32=end['args']['grid'][0]==32
    want=['linear','splitk','top8','align','sort_ids','quant','gemm','silu','quant','gemm','reduce'] if batch32 else ['linear','top8','align','quant','gemm','silu','quant','gemm','reduce']
    routed=streams[route_stream][max(0,j-len(want)+1):j+1]
    labels=[r['op'] for r in routed]
    if labels!=want:
        skipped[str(labels)]+=1;continue
    shared_want=['copy','linear','splitk','silu','linear'] if batch32 else ['copy','linear','silu','linear']
    i=local_index[id(end)]; shared=streams[main][max(0,i-len(shared_want)):i]
    if [r['op'] for r in shared]!=shared_want:continue
    if main==route_stream or abs(shared[0]['ts']-routed[0]['ts'])>20:continue
    def intervals(rows):return [(r['ts'],r['ts']+r['dur']) for r in rows]
    ri=intervals(routed);si=intervals(shared)
    u=union(ri+si);overlap=union(ri)+union(si)-u
    names=['gate','gate_splitk','top8','align','sort_ids','quant1','fc1','silu','quant2','fc2','reduce'] if batch32 else ['gate','top8','align','quant1','fc1','silu','quant2','fc2','reduce']
    vals={k:r['dur'] for k,r in zip(names,routed)}
    vals['routing_union']=union(intervals([r for n,r in zip(names,routed) if n in ('gate','gate_splitk','top8')]))
    vals['reorder_union']=union(intervals([r for n,r in zip(names,routed) if n in ('align','sort_ids')]))
    vals['expert_union']=union(intervals([r for n,r in zip(names,routed) if n in ('fc1','silu','fc2')]))
    vals['merge_union']=union(intervals([red,end]))
    vals.update(shared_copy=shared[0]['dur'],shared_branch=union(si),route_branch=union(ri),
                join=end['dur'],branch_overlap=overlap,span=end['ts']+end['dur']-min(ri[0][0],si[0][0]),
                fc1_fc2_union=union(intervals([r for r in routed if r["op"]=="gemm"])))
    origin=min(ri[0][0],si[0][0])
    examples.append([dict(stream=stream,op=label,start_us=round(ev['ts']-origin,3),end_us=round(ev['ts']+ev['dur']-origin,3)) for stream,ops,events in [('routed',names,routed),('shared',shared_want,shared),('join',['join'],[end])] for label,ev in zip(ops,events)])
    all_intervals=intervals(routed+shared+[end])
    full=union(all_intervals)
    for name, subset in [('silu_quant2',{'silu','quant2'}),('all_quant',{'quant1','quant2'}),('sort',{'align','sort_ids'})]:
        other=[event for n,event in zip(names,routed) if n not in subset]
        vals[name+'_exclusive']=full-union(intervals(other+shared+[end]))
    for k,v in vals.items():measures[k].append(v)
summary={'layers':len(measures['span']),'total_join':sum(r['op']=='join' for r in kernels),'median_us':{k:round(statistics.median(v),3) for k,v in measures.items() if v},'nonmatching_patterns':skipped.most_common(5)}
if examples:
    target=statistics.median(measures["span"])
    index=min(range(len(examples)),key=lambda i:abs(measures["span"][i]-target))
    summary["representative_layer"]=examples[index]
print(json.dumps(summary,indent=2))
