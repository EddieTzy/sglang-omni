"""Test decode-only expert weight cache policies in the full model."""
from pathlib import Path
import json
import traceback

stage=Path('/home/tzy/drama3-profile-dec13/moe-continuation')
source=(stage/'service_next.py').read_text().split('plan=[')[0]
exec(compile(source,'expert-cache-trial-setup','exec'))
kernel_path='/sgl-workspace/sglang/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py'
original_kernel=dtar(kernel_path)

def cache_kernel(policy):
    before,body=original_kernel.split('def fused_moe_kernel(',1)
    marker='    A_OUTPUT_SLICE_K: tl.constexpr = 0,\n'
    body=substitute(body,marker,marker+'    EXPERT_CACHE_MODE: tl.constexpr = 0,\n')
    load='b = tl.load(b_ptrs)'
    assert body.count(load)==1
    replacement='''if EXPERT_CACHE_MODE == 1:
                b = tl.load(b_ptrs, eviction_policy="evict_first")
            elif EXPERT_CACHE_MODE == 2:
                b = tl.load(b_ptrs, cache_modifier=".cg")
            else:
                b = tl.load(b_ptrs)'''
    body=body.replace(load,replacement)
    mode=1 if policy=='streaming' else 2
    marker='            FUSE_SWIGLU=fuse_swiglu,\n'
    body=substitute(body,marker,marker+f'            EXPERT_CACHE_MODE={mode} if use_fp8_w8a8 and topk_ids.numel() <= 256 else 0,\n')
    result=before+'def fused_moe_kernel('+body
    compile(result,kernel_path,'exec')
    return result

checks={}
for label,policy in [('CacheStreaming','streaming'),('CacheL2','l2'),('CacheReference',None)]:
    print('START CACHE',label,flush=True)
    try:
        override=(original_kernel,cache_kernel(policy)) if policy else None
        name=create_next(label,None,kernel_override=override)
        with serve(name):
            validate(label)
            verdict=compare('Reference',label)
            checks[label]=verdict
            if all(verdict.values()):perf(label,verdict)
    except Exception as error:
        checks[label]=dict(error=repr(error))
        traceback.print_exc()
    (out/'cache-verdict.json').write_text(json.dumps(checks,indent=2))
print('CACHE COMPLETE',flush=True)
