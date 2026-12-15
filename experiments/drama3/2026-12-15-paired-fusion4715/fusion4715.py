"""Fixed PR #4715. Cold starts with isolated operator changes and two controls."""
from pathlib import Path
import sys
import traceback
stage = Path('/home/tzy/drama3-profile-dec13/moe-continuation')
source = (stage/'pr4715_aba.py').read_text()
prelude, run = source.split("for label in ['PR4715First','PR4715Four','PR4715Last']:\n")
prelude = prelude.replace('pr4715_scheduler.py','fusion4715_scheduler.py')
prelude = prelude.replace("    if choice is None:\n        binds['/pr4715']", """    for target, local in extra_files.items():
        binds[target] = str(local)+':'+target+':ro'
    if True:
        binds['/pr4715']""")
exec(compile(prelude,'fixed-config','exec'))
assert subprocess.check_output(['git','hash-object',str(cfg_file)],text=True).strip()=='9354b9ab5e2cde6e6cd42d71de463487dbb32fd2'
prior = root/'c1-c32-exact-fusion-v1'
def activation():
    result=fuse(baseline_source)
    marker='        elif use_dense_fp8:\n'
    return substitute(result, marker, marker+'            logger.warning_once("PR4715 fused activation and group quant active")\n')
def candidate_source(choice):
    return activation()
targets={
 'Share':('/sgl-workspace/sglang/python/sglang/srt/models/qwen2_moe.py','share-hidden-input'),
 'Gather':('/opt/sglang-omni/sglang_omni/models/fishaudio_drama3/model_inputs.py','decode-state-gather'),
 'Host':('/opt/sglang-omni/sglang_omni/models/fishaudio_drama3/model_runner.py','reuse-host-token')}
run=run.replace("label=='PR4715Four'","'Act' in options").replace("expected=four_stage","expected=activation()")
a=run.index('        lines=')
b=run.index("        (dest/'armed')",a)
run=run[:a]+"""        assert 'Using MoE kernel config from /pr4715/' in logs and cfg_name in logs
        for path,local in extra_files.items():
            assert docker('exec',name,'sha256sum',path).split()[0]==sha(local.read_bytes())
        if 'Act' in options:
            assert 'PR4715 fused activation and group quant active' in logs
        print('Config and mounts verified', label,flush=True)
"""+run[b:]
run=run.replace("if label!='PR4715First':","if label != 'F4715A1':").replace("ref=stage/'PR4715First'","ref=stage/'F4715A1'")
run=run.replace("        results=[]","        assert samples==json.loads((stage/'PR4715First/matrix-exact.json').read_text())\n        results=[]")
run=compile('for label in [trial_name]:\n'+run,'matrix-trial','exec')
for item in sys.argv[1:]:
    trial_name='F4715'+item
    options=item.split('_')
    extra_files={target:prior/(file+'.py') for option,(target,file) in targets.items() if option in options}
    try:
        exec(run)
    except Exception:
        traceback.print_exc()
        if item=='A1':raise
