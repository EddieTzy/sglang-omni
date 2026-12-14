"""Replay captured routes with a range of resident grid sizes."""
from pathlib import Path
import json
src=Path('/verify/grouped_micro.py').read_text().split('rows=[]')[0]
exec(src)
fn=load('Persistent')
base=fn.__globals__['_persistent_experts']
results=[]
with get_context().override_server_args(),get_parallel().override(tp_group=None),override_config(cfg),torch.inference_mode():
    for m in [1,4,8]:
        saved=torch.load('/captures/experts-'+('1' if m==1 else '32')+'.pt',map_location='cuda',weights_only=False)
        for offset in ([0] if m==1 else [0,8,16,24]):
            args=dict(saved)
            for key in ['hidden_states','topk_ids','topk_weights']:
                args[key]=saved[key][offset:offset+m].contiguous()
            reference,x=graph(original)
            for up,down in [(376,376),(188,188),(188,376),(376,188),(376,752),(752,752),(564,564),(256,512),(512,1024),(128,256)]:
                class SizedGrid:
                    def __getitem__(self,grid):
                        def run(*a,**kw):
                            n=a[10]
                            return base[(min(up if n==1024 else down,m*8*(n//64)),)](*a,**kw)
                        return run
                fn.__globals__['_persistent_experts']=SizedGrid()
                candidate,y=graph(fn)
                assert torch.equal(x,y),(m,offset,up,down)
                row=dict(m=m,offset=offset,up=up,down=down,reference=timing(reference),trial=timing(candidate))
                results.append(row)
            print(m,offset,len(results),flush=True)
            (root/'tune148.json').write_text(json.dumps(results,indent=2))
