from pathlib import Path
import sys
stage=Path('/home/tzy/drama3-profile-dec13/moe-continuation')
exec((stage/'service_next.py').read_text().split('plan=[')[0])
path='/sgl-workspace/sglang/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py'
original=dtar(path)
def transform(kind):
    text=original
    marker='    grid = lambda META: (\n'
    if kind in ("Grouped","Persistent","Persistent2"):
        extra="""    if (use_fp8_w8a8 and tuple(B.shape) in ((256,1024,2048),(256,2048,512))
            and topk_ids.numel() <= 256 and not c_sorted and not a_use_tma and not b_use_tma
            and bias is None and not fuse_swiglu and not fuse_sum_all_reduce):
        total=sorted_token_ids.numel()//16*(B.shape[1]//64)
        _persistent_experts[(min(total, 376),)](
            A,B,A_scale,B_scale,sorted_token_ids,expert_ids,num_tokens_post_padded,
            topk_weights,C,topk_ids.numel(),B.shape[1],B.shape[2],top_k,mul_routed_weight,
            A_scale.stride(0),A_scale.stride(1),B_scale.stride(0),B_scale.stride(1),B_scale.stride(2),
            num_warps=4,num_stages=4)
        return
"""
        text+="""

@triton.jit
def _persistent_experts(a,b,sa,sb,order,experts,padded,weights,c,valid,
                        N:tl.constexpr,K:tl.constexpr,repeat:tl.constexpr,weighted:tl.constexpr,
                        asm0,asm1,bsm0,bsm1,bsm2):
    tiles=tl.load(padded)//16*(N//64)
    for tile in tl.range(tl.program_id(0),tiles,tl.num_programs(0),num_stages=1):
        block=tile//(N//64)
        col=tile%(N//64)
        e=tl.load(experts+block).to(tl.int64)
        rows=tl.load(order+block*16+tl.arange(0,16)).to(tl.int64)
        mask=rows<valid
        n=col*64+tl.arange(0,64)
        x=rows//repeat
        acc=tl.zeros((16,64),tl.float32)
        for i in tl.range(0,K//128,num_stages=4):
            k=i*128+tl.arange(0,128)
            av=tl.load(a+x[:,None]*K+k[None,:],mask=mask[:,None],other=0.)
            bv=tl.load(b+e*N*K+n[None,:]*K+k[:,None])
            sx=tl.load(sa+x*asm0+i*asm1,mask=mask,other=0.)
            sw=tl.load(sb+e*bsm0+(col//2)*bsm1+i*bsm2)
            acc+=tl.dot(av,bv)*(sx[:,None]*sw)
        if weighted:
            acc*=tl.load(weights+rows,mask=mask,other=0.)[:,None]
        tl.store(c+rows[:,None]*N+n[None,:],acc.to(tl.bfloat16),mask=mask[:,None])
"""
    if kind=="Grouped":
        extra=extra.replace("min(total, 376)", "total")
        text=text.replace("    for tile in tl.range(tl.program_id(0),tiles,tl.num_programs(0),num_stages=1):",
                          "    tile = tl.program_id(0)\n    if tile < tiles:")
    elif kind=="Persistent2":
        extra=extra.replace("min(total, 376)", "min(total, 752)")
    return substitute(text,marker,extra+marker)
for label in sys.argv[1:]:
    print('START',label,flush=True)
    override=None if label.startswith('GroupedBase') else (original,transform(label.split('_')[0]))
    try:
        with serve(create_next(label,None,override)):
            validate(label)
            ok=compare('GroupedBase',label)
            if all(ok.values()):perf(label,ok)
    except Exception:
        traceback.print_exc()
print('DONE',flush=True)
