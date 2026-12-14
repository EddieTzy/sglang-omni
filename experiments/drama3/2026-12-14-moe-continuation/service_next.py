"""Full-service A/B/A against the last verified Drama3 source, with exact PCM checks."""
from pathlib import Path
import hashlib
import json
import subprocess
import time
import traceback

root=Path('/home/tzy/drama3-profile-dec13')
out=root/'moe-continuation'
baseline_file=out/'baseline-fused_moe.py'
baseline_source=baseline_file.read_text()
metadata=json.loads((out/'baseline.json').read_text())
assert hashlib.sha256(baseline_source.encode()).hexdigest()==metadata['source_sha256']

source=(root/'c1-c32-exact-fusion-v1/experiment.py').read_text().split("assert docker('ps','--format'")[0]
source=source.replace("out = root/'c1-c32-exact-fusion-v1'", "out = root/'moe-continuation'")
source=source.replace("base = 'drama3-moe-verify-ref1'", "base = 'drama3-moe14-confirmb'")
start,end=source.index('common=['),source.index('def create(')
source=source[:start]+'common=[]\nfusion=None\n'+source[end:]
exec(compile(source,'verified-service-harness','exec'))
assert not docker('ps','-q'), 'GPU is already occupied'
fused_path='/sgl-workspace/sglang/python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py'

def candidate_source(choice):
    result=baseline_source
    for prefix,updates in [('config',choice.get('up',{})),('down_config',choice.get('down',{}))]:
        for key,value in updates.items():
            old=f"        {prefix}[{key!r}] = {metadata['config'][key]}\n"
            result=substitute(result,old,f'        {prefix}[{key!r}] = {value}\n')
    if choice.get('fuse'):
        result=fuse(result)
    compile(result,fused_path,'exec')
    return result

def create_next(label,choice,kernel_override=None):
    dest=out/label
    dest.mkdir(exist_ok=True)
    text=baseline_source if choice is None else candidate_source(choice)
    file=out/(label+'-fused.py');file.write_text(text)
    import difflib
    (out/(label+'.patch')).write_text(''.join(difflib.unified_diff(baseline_source.splitlines(True),text.splitlines(True),
        fromfile='a/python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py',
        tofile='b/python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py')))
    original=json.loads(docker('inspect',base))[0]
    config=dict(original['Config'],Image=original['Image'],Hostname='')
    host=dict(original['HostConfig'])
    # Each destination has one source. The immutable baseline replaces the old trial mount.
    binds={entry.split(':')[1]:entry for entry in host['Binds']}
    binds['/verify']=str(dest)+':/verify'
    binds[fused_path]=str(file)+':'+fused_path+':ro'
    if kernel_override is not None:
        kernel_path='/sgl-workspace/sglang/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py'
        kernel_file=out/(label+'-kernel.py')
        original_kernel,modified_kernel=kernel_override
        compile(modified_kernel,kernel_path,'exec')
        kernel_file.write_text(modified_kernel)
        binds[kernel_path]=str(kernel_file)+':'+kernel_path+':ro'
        (out/(label+'-kernel.patch')).write_text(''.join(difflib.unified_diff(
            original_kernel.splitlines(True),modified_kernel.splitlines(True),
            fromfile='a/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py',
            tofile='b/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py')))
    host['Binds']=list(binds.values())
    name='drama3-moe-next-'+label.lower()
    assert name not in docker('ps','-a','--format','{{.Names}}').splitlines(), 'trial label already exists'
    body=json.dumps(dict(**config,HostConfig=host)).encode()
    reply=subprocess.run(['sudo','-n','curl','-fsS','--unix-socket','/var/run/docker.sock','-H','Content-Type: application/json',
        '--data-binary','@-','http://localhost/containers/create?name='+name],input=body,capture_output=True,check=True)
    response=json.loads(reply.stdout)
    assert response.get('Id'),response
    return name

def check_previous_reference():
    current=json.loads((out/'Reference'/'exact.json').read_text())
    previous=json.loads((root/'moe-dec14/ConfirmB/exact.json').read_text())
    verdict={}
    for mode in ['c1','c32']:
        fields=['shape','dtype','codes','hash']
        verdict[mode]=all(all(a[key]==b[key] for key in fields) for a,b in zip(current[mode],previous[mode],strict=True))
    verdict['layout']=(out/'Reference/layout.log').read_text()==(root/'moe-dec14/ConfirmB/layout.log').read_text()
    (out/'previous-baseline-verdict.json').write_text(json.dumps(verdict,indent=2))
    assert all(verdict.values()),verdict
    print('Frozen baseline reproduces previous codes and PCM',verdict,flush=True)

plan=[('Reference',None),('Up7',dict(up=dict(num_stages=7))),
      ('Up5Down2',dict(up=dict(num_stages=5),down=dict(num_stages=2))),
      ('Fusion',dict(fuse=True)),('Reference2',None)]
checks={}
for label,choice in plan:
    print('START',label,choice,flush=True)
    try:
        name=create_next(label,choice)
        with serve(name):
            validate(label)
            if label=='Reference':
                check_previous_reference()
                ok=dict(c1=True,c32=True)
            else:ok=compare('Reference',label)
            checks[label]=ok
            if all(ok.values()):perf(label,ok)
    except Exception as error:
        checks[label]=dict(error=repr(error))
        traceback.print_exc()
        if label=='Reference':raise
    (out/'service-verdict.json').write_text(json.dumps(checks,indent=2))
print('SERVICE COMPLETE',flush=True)
