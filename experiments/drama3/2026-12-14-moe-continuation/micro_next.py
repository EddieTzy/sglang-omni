"""Screen expert memory strategies against the verified 16/64/128, four-stage baseline."""
from pathlib import Path
import hashlib
import json

previous=Path('/home/tzy/drama3-profile-dec13/moe-dec14')
saved=json.loads(Path('/verify/baseline.json').read_text())
baseline=Path('/verify/baseline-fused_moe.py').read_bytes()
assert hashlib.sha256(baseline).hexdigest()==saved['source_sha256']
baseline_config=saved['config']
old=(previous/'micro.py').read_text() if previous.exists() else Path('/prior/micro.py').read_text()
prefix=old.split('choices=[')[0]
exec(compile(prefix,'micro-helpers','exec'))

choices=[dict(name='baseline')]
for up_stages in [3,5,6,7,8]:
    choices.append(dict(name=f'up_stages_{up_stages}',up_config=dict(num_stages=up_stages)))
for down_stages in [1,2,3,5]:
    choices.append(dict(name=f'down_stages_{down_stages}',down_config=dict(num_stages=down_stages)))
for group in [2,4,8,16,32]:
    choices.append(dict(name=f'group_{group}',config=dict(GROUP_SIZE_M=group)))
for warps in [2,8]:
    choices.append(dict(name=f'warps_{warps}',config=dict(num_warps=warps)))
for n in [32,128]:
    choices.append(dict(name=f'up_n_{n}',up_config=dict(BLOCK_SIZE_N=n)))
    choices.append(dict(name=f'down_n_{n}',down_config=dict(BLOCK_SIZE_N=n)))
for mode in ['up','down','both']:
    choices.append(dict(name='tma_'+mode,tma=mode))
for cache,eviction,name in [('.cg','','l2_only'),('.ca','','l1_l2'),('','evict_first','streaming'),('','evict_last','retain')]:
    choices.append(dict(name=name,cache=cache,eviction=eviction))
for up_stages in [5,6]:
    for down_stages in [2,3]:
        choices.append(dict(name=f'up{up_stages}_down{down_stages}',
            up_config=dict(num_stages=up_stages),down_config=dict(num_stages=down_stages)))
for weights in ['w1','w2','both']:
    choices.append(dict(name='transpose_'+weights,layout=weights))

tail=old[old.index('def configure(choice):'):]
tail=tail.replace("up.update(choice.get('config',{}));down.update(choice.get('config',{}))",
    "up.update(baseline_config); down.update(baseline_config)\n        up.update(choice.get('config',{})); down.update(choice.get('config',{}))\n        up.update(choice.get('up_config',{}))")
tail=tail.replace("root/'CaptureReal'/f'experts-{m}.pt'", "Path('/captures')/f'experts-{m}.pt'")
tail=tail.replace("choice['name']=='original'", "choice['name']=='baseline'")
exec(compile(tail,'next-baseline-micro','exec'))
