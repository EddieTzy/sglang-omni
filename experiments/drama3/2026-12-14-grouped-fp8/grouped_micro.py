from pathlib import Path
import importlib.util,json,sys,torch,statistics
from sglang.srt.runtime_context import get_context,get_parallel
from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe as fm
from sglang.srt.layers.moe.moe_runner.triton_utils import override_config
root=Path('/verify')
cfg=json.loads((root/'baseline.json').read_text())['config']
original=fm.invoke_fused_moe_kernel
def load(label):
    name='test_'+label
    spec=importlib.util.spec_from_file_location(name,root/(label+'-kernel.py'))
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod.invoke_fused_moe_kernel
def graph(fn):
    fm.invoke_fused_moe_kernel=fn
    for _ in range(3):out=fm.fused_experts_impl(**args)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):out=fm.fused_experts_impl(**args)
    g.replay()
    torch.cuda.synchronize()
    return g,out.clone()
def timing(g):
    times=[]
    for _ in range(15):
        flush.zero_()
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        g.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end)*1000)
    return statistics.median(times)
flush=torch.empty(256*1024*1024,dtype=torch.uint8,device='cuda')
rows=[]
with get_context().override_server_args(),get_parallel().override(tp_group=None),override_config(cfg),torch.inference_mode():
    fn=load(sys.argv[1])
    for m in [1,32]:
        args=torch.load(f'/captures/experts-{m}.pt',map_location='cuda',weights_only=False)
        reference,x=graph(original)
        candidate,y=graph(fn)
        diff=(x!=y).flatten().nonzero()
        first=int(diff[0]) if len(diff) else None
        r=dict(m=m,count=len(diff),first=first,total=x.numel(),base_us=timing(reference),candidate_us=timing(candidate))
        if first is not None:r['values']=[float(v.flatten()[first]) for v in [x,y]]
        print(r,flush=True)
        rows.append(r)
        (root/(sys.argv[1]+'-micro.json')).write_text(json.dumps(rows,indent=2))
