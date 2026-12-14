"""Paired cold/hot-L2 trials on saved real Drama3 routed expert inputs."""
import copy
import importlib.util
import inspect
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe as fm
from sglang.kernels.ops.moe import fused_moe_triton_kernels as original_kernel

root=Path('/verify')
original_config=fm.try_get_optimal_moe_config
original_invoke=fm.invoke_fused_moe_kernel
original_experts=fm.fused_experts_impl
layout_source=inspect.getsource(original_experts)
for key in ['w1','w2']:
    layout_source=layout_source.replace(f'assert {key}.is_contiguous(),',f'assert ({key}.is_contiguous() or {key}.transpose(-1, -2).is_contiguous()),')
layout_namespace=dict(original_experts.__globals__)
exec(compile(layout_source,'layout-experts','exec'),layout_namespace)
layout_experts=layout_namespace['fused_experts_impl']
source=Path(original_kernel.__file__).read_text()
variants={}
def kernel_variant(name,cache='',eviction=''):
    if not cache and not eviction:return original_invoke
    before,body=source.split('def fused_moe_kernel(',1)
    opts=(f', cache_modifier="{cache}"' if cache else '')+(f', eviction_policy="{eviction}"' if eviction else '')
    old='b = tl.load(b_ptrs)'
    assert body.count(old)==1
    body=body.replace(old,'b = tl.load(b_ptrs'+opts+')')
    path=root/('kernel_'+name+'.py');path.write_text(before+'def fused_moe_kernel('+body)
    spec=importlib.util.spec_from_file_location('moe14_'+name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    variants[name]=module
    return module.invoke_fused_moe_kernel

choices=[dict(name='original')]
for cache,eviction,name in [('.cg','','l2_only'),('.ca','','l1_l2'),('','evict_first','streaming'),('','evict_last','retain')]:
    choices.append(dict(name=name,cache=cache,eviction=eviction))
for bm,bn in [(16,64),(16,128),(32,128),(64,128),(16,256)]:
    for stages in [1,2,4]:
        choices.append(dict(name=f'm{bm}n{bn}s{stages}',config=dict(BLOCK_SIZE_M=bm,BLOCK_SIZE_N=bn,BLOCK_SIZE_K=128,GROUP_SIZE_M=1,num_warps=4,num_stages=stages)))
for mode in ['up','down','both']:
    for bm in [16,64]:
        choices.append(dict(name=f'tma_{mode}_{bm}',tma=mode,config=dict(BLOCK_SIZE_M=bm,BLOCK_SIZE_N=128,BLOCK_SIZE_K=128,GROUP_SIZE_M=1,num_warps=4,num_stages=3)))
for warps in [4,8]:
    choices.append(dict(name=f'wide_w{warps}',config=dict(BLOCK_SIZE_M=32,BLOCK_SIZE_N=256,BLOCK_SIZE_K=128,GROUP_SIZE_M=1,num_warps=warps,num_stages=2)))
for weights in ['w1','w2','both']:
    choices.append(dict(name='transpose_'+weights,layout=weights))
for bn,stages in [(64,4),(128,2),(128,4)]:
    choices.append(dict(name=f'tma_up_mixed_down{bn}s{stages}',tma='up',
        config=dict(BLOCK_SIZE_M=16,BLOCK_SIZE_N=128,BLOCK_SIZE_K=128,GROUP_SIZE_M=1,num_warps=4,num_stages=3),
        down_config=dict(BLOCK_SIZE_N=bn,num_stages=stages)))

def configure(choice):
    def lookup(*args,**kwargs):
        up,(down,_) = original_config(*args,**kwargs)
        up=copy.deepcopy(up);down=copy.deepcopy(down or up)
        up.update(choice.get('config',{}));down.update(choice.get('config',{}))
        down.update(choice.get('down_config',{}))
        if choice.get('tma') in ['up','both']:up['USE_TMA']=True
        if choice.get('tma') in ['down','both']:down['USE_TMA']=True
        return up,(down,max(up['BLOCK_SIZE_M'],down['BLOCK_SIZE_M']))
    fm.try_get_optimal_moe_config=lookup
    fm.invoke_fused_moe_kernel=kernel_variant(choice['name'],choice.get('cache',''),choice.get('eviction',''))

def graph_for(args,choice):
    configure(choice)
    impl=layout_experts if choice.get('layout') else original_experts
    layout_namespace['try_get_optimal_moe_config']=fm.try_get_optimal_moe_config
    layout_namespace['invoke_fused_moe_kernel']=fm.invoke_fused_moe_kernel
    for _ in range(3):out=impl(**args)
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=impl(**args)
    return graph,out

scrub=torch.empty(256*1024*1024,dtype=torch.uint8,device='cuda')
def measure(graph,cold):
    trials=[]
    for _ in range(9):
        if cold:scrub.zero_()
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(1 if cold else 30):graph.replay()
        end.record();end.synchronize()
        trials.append(start.elapsed_time(end)*1000/(1 if cold else 30))
    return statistics.median(trials)

results=[]
with torch.inference_mode(),get_context().override_server_args(),get_parallel().override(tp_group=None):
    for m in [1,32]:
        saved=torch.load(root/'CaptureReal'/f'experts-{m}.pt',weights_only=False)
        args={k:v.cuda() if isinstance(v,torch.Tensor) else v for k,v in saved.items()}
        assert not args['inplace']
        assert args['hidden_states'].isfinite().all() and torch.count_nonzero(args['hidden_states']).item()>0
        print('ROUTING',m,'unique_experts',args['topk_ids'].unique().numel(),
              'distinct_routes',torch.unique(args['topk_ids'],dim=0).size(0),flush=True)
        refg,refout=graph_for(args,choices[0])
        refg.replay()
        torch.cuda.synchronize()
        refout=refout.clone()
        print('INPUT',m,{k:(list(v.shape),str(v.dtype)) for k,v in args.items() if isinstance(v,torch.Tensor)},flush=True)
        for choice in choices:
            row=dict(m=m,choice=choice)
            try:
                candidate_args=dict(args)
                for key in ['w1','w2']:
                    if choice.get('layout') in [key,'both']:
                        candidate_args[key]=args[key].transpose(-1,-2).contiguous().transpose(-1,-2)
                g,out=graph_for(candidate_args,choice)
                g.replay();torch.cuda.synchronize()
                delta=(out.float()-refout.float()).abs()
                row.update(equal=torch.equal(refout,out),max_abs=delta.max().item(),different=torch.count_nonzero(delta).item())
                times=[]
                for reverse in [False,True,False]:
                    pair={}
                    for label,graph in ([('base',refg),('candidate',g)] if not reverse else [('candidate',g),('base',refg)]):
                        pair[label+'_cold_us']=measure(graph,True)
                        pair[label+'_hot_us']=measure(graph,False)
                    times.append(pair)
                row['rounds']=times
                row['cold_ratio']=statistics.median(t['candidate_cold_us']/t['base_cold_us'] for t in times)
                row['hot_ratio']=statistics.median(t['candidate_hot_us']/t['base_hot_us'] for t in times)
                del g,out,candidate_args
            except Exception as exc:row['error']=repr(exc)
            results.append(row)
            if choice['name']=='original' and not row.get('equal'):
                raise RuntimeError('reference graph did not reproduce its own output')
            (root/'micro.json').write_text(json.dumps(results,indent=2))
            print('RESULT',m,choice['name'],row.get('equal'),row.get('cold_ratio'),row.get('hot_ratio'),row.get('error',''),flush=True)
        del args,saved,refg,refout
        torch.cuda.empty_cache()
print('MICRO COMPLETE',flush=True)
