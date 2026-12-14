"""Fresh-service validation and paired performance for real-input micro finalists."""
from pathlib import Path
import copy
import json
import statistics
import time
import traceback

root=Path('/home/tzy/drama3-profile-dec13')
out=root/'moe-dec14'
for _ in range(900):
    text=(out/'micro.log').read_text()
    if 'MICRO COMPLETE' in text:break
    if 'Traceback' in text and 'RESULT' not in text:raise RuntimeError(text[-2500:])
    time.sleep(2)
else:raise RuntimeError('expert sweep timeout')

rows=json.loads((out/'micro.json').read_text())
assert all(row.get('equal') for row in rows if row['choice']['name']=='original'), 'invalid reference replay'
rank=[]
for one in rows:
    if one['m']!=1 or not one.get('equal') or one['choice']['name']=='original' or one['choice'].get('layout'):continue
    other=next((r for r in rows if r['m']==32 and r['choice']['name']==one['choice']['name']),{})
    if not other.get('equal'):continue
    cold=[one['cold_ratio'],other['cold_ratio']]
    hot=[one['hot_ratio'],other['hot_ratio']]
    if min(cold)<.98 and max(cold)<1.05 and max(hot)<1.10:
        rank.append((sum(cold),one['choice']))
rank.sort(key=lambda r:r[0])
chosen=[v for _,v in rank[:2]]
(out/'shortlist.json').write_text(json.dumps(chosen,indent=2))
print('SHORTLIST',chosen,flush=True)

source=(root/'c1-c32-exact-fusion-v1/experiment.py').read_text().split("assert docker('ps','--format'")[0]
source=source.replace("out = root/'c1-c32-exact-fusion-v1'", "out = root/'moe-dec14'")
source=source.replace("name='drama3-exact2-'", "name='drama3-moe14-'")
exec(compile(source,'exact-service-harness','exec'))
for _ in range(30):
    active=docker('ps','--format','{{.Names}}')
    if not active:break
    assert active=='drama3-moe14-micro', active
    time.sleep(1)
else:raise RuntimeError('micro replay did not release GPU')

def choices_patch(s,choice):
    anchor='    # Copy config to avoid mutating the lru_cached dict returned by\n'
    snippet='''    if (num_tokens <= 32 and use_fp8_w8a8 and tuple(block_shape or ()) == (128, 128)
            and tuple(w1.shape) == (256, 1024, 2048)
            and tuple(w2.shape) == (256, 2048, 512)):
        config = dict(config)
        down_config = dict(down_config or config)
'''
    for key,value in choice.get('config',{}).items():
        snippet+=f'        config[{key!r}] = {value!r}\n        down_config[{key!r}] = {value!r}\n'
    for key,value in choice.get('down_config',{}).items():
        snippet+=f'        down_config[{key!r}] = {value!r}\n'
    if choice.get('tma') in ['up','both']:snippet+='        config["USE_TMA"] = True\n'
    if choice.get('tma') in ['down','both']:snippet+='        down_config["USE_TMA"] = True\n'
    snippet+=f'        logger.warning_once("MoE14 {choice["name"]} active up=%s down=%s", str(config), str(down_config))\n'
    return substitute(s,anchor,snippet+anchor)

kernel_path='/sgl-workspace/sglang/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py'
fused_path='/sgl-workspace/sglang/python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py'
def patches(choice,label):
    result=[]
    if choice.get('config') or choice.get('tma'):
        result.append(mount_source(fused_path,label+'-config',lambda s:choices_patch(s,choice)))
    if choice.get('cache') or choice.get('eviction'):
        def kernel(s):
            before,body=s.split('def fused_moe_kernel(',1)
            opts=(f', cache_modifier="{choice["cache"]}"' if choice.get('cache') else '')
            opts+=(f', eviction_policy="{choice["eviction"]}"' if choice.get('eviction') else '')
            return before+'def fused_moe_kernel('+substitute(body,'b = tl.load(b_ptrs)','b = tl.load(b_ptrs'+opts+')')
        result.append(mount_source(kernel_path,label+'-cache',kernel))
    return result

checks={}
labels=[('A',None),*[(f'B{i+1}',v) for i,v in enumerate(chosen)],('A2',None)]
try:
    for label,choice in labels:
        print('START',label,choice,flush=True)
        if label=='A' and (out/label/'perf.json').exists():
            checks[label]=dict(c1=True,c32=True)
            print('Reusing completed original A evidence',flush=True)
            continue
        try:
            name=create(label,patches(choice,label) if choice else [])
            with serve(name):
                validate(label)
                ok=dict(c1=True,c32=True) if label=='A' else compare('A',label)
                checks[label]=ok
                if all(ok.values()):perf(label,ok)
        except Exception as error:
            checks[label]={'error':repr(error)}
            traceback.print_exc()
            if label=='A':raise
        (out/'service-verdict.json').write_text(json.dumps(checks,indent=2))
except Exception:
    traceback.print_exc()
    raise
print('SERVICE COMPLETE',flush=True)
