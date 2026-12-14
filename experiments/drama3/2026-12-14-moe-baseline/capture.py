"""Capture real first-layer routed inputs without changing sampling or weights."""
from pathlib import Path
import json

root = Path('/home/tzy/drama3-profile-dec13')
source = (root/'c1-c32-exact-fusion-v1/experiment.py').read_text()
source = source.split("assert docker('ps','--format'")[0]
source = source.replace("out = root/'c1-c32-exact-fusion-v1'", "out = root/'moe-dec14'")
source = source.replace("name='drama3-exact2-'", "name='drama3-moe14-'")
exec(compile(source, 'reused-exact-harness', 'exec'))

def capture(s):
    marker='    padded_size = padding_size\n'
    snippet='''    global _moe_probe
    if '_moe_probe' not in globals():
        _moe_probe = {}
    if hidden_states.shape[0] in (1, 32):
        size = hidden_states.shape[0]
        if size not in _moe_probe:
            arguments = locals().copy()
            names = ('hidden_states', 'w1', 'w2', 'topk_weights', 'topk_ids',
                     'b1', 'b2', 'inplace', 'activation', 'is_gated',
                     'apply_router_weight_on_input', 'use_fp8_w8a8', 'use_int8_w8a8',
                     'use_int8_w8a16', 'use_int4_w4a16', 'per_channel_quant',
                     'w1_scale', 'w2_scale', 'w1_zp', 'w2_zp', 'a1_scale', 'a2_scale',
                     'block_shape', 'no_combine', 'routed_scaling_factor',
                     'gemm1_alpha', 'gemm1_limit', 'filter_expert', 'swiglu_limit',
                     'gate_up_interleaved', 'a1_q', 'fuse_swiglu_interleaved',
                     'defer_sum', 'no_combine_keep_router_weight', 'w2_block_shape')
            _moe_probe[size] = {key: arguments[key] for key in names}
            for key in ('hidden_states', 'topk_weights', 'topk_ids', 'a1_q'):
                if isinstance(arguments[key], torch.Tensor):
                    _moe_probe[size][key] = torch.empty_like(arguments[key])
        if _moe_probe[size]['w1'].data_ptr() == w1.data_ptr():
            for key, value in (('hidden_states', hidden_states), ('topk_weights', topk_weights),
                               ('topk_ids', topk_ids), ('a1_q', a1_q)):
                if isinstance(value, torch.Tensor):
                    _moe_probe[size][key].copy_(value)
'''
    before, implementation = s.split('def fused_experts_impl(', 1)
    return before + 'def fused_experts_impl(' + substitute(implementation,marker,snippet+marker)

def save_after_graph(s):
    snippet='''    def save_moe_probe(self, requests):
        if len(requests) in (1, 32):
            from pathlib import Path
            from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe as probe_module
            target = Path('/verify') / ('experts-' + str(len(requests)) + '.pt')
            if Path('/verify/capture').is_file() and not target.exists():
                snapshot = probe_module._moe_probe[len(requests)]
                snapshot = {key: value.detach().cpu() if isinstance(value, torch.Tensor)
                            else value for key, value in snapshot.items()}
                torch.save(snapshot, target)
'''
    s=substitute(s,'    def post_decode(\n',snippet+'\n    def post_decode(\n')
    marker='        frames = self.decode_buffers.sampled_frames[: len(requests)].clone()\n'
    s=substitute(s,marker,marker+'        self.save_moe_probe(requests)\n')
    marker='            frames = launch_buf[: len(requests)]\n'
    return substitute(s,marker,marker+'            self.save_moe_probe(requests)\n')

assert not docker('ps','-q'), 'GPU service already running'
extra=mount_source('/sgl-workspace/sglang/python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py', 'capture-experts', capture)
save=mount_source('/opt/sglang-omni/sglang_omni/models/fishaudio_drama3/model_runner.py','save-real-experts',save_after_graph)
name=create('CaptureReal',[extra,save])
dest=out/'CaptureReal'
try:
    with serve(name):
        (dest/'capture').touch()
        validate('CaptureReal')
finally:
    (dest/'capture').unlink(missing_ok=True)
print('CAPTURE COMPLETE', flush=True)
