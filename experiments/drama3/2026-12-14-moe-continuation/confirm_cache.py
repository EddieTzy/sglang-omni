"""Confirm any full-model expert-cache gain against the same frozen baseline."""
from pathlib import Path
import concurrent.futures as futures
import json
import statistics
import time

stage=Path('/home/tzy/drama3-profile-dec13/moe-continuation')
for _ in range(1800):
    log=(stage/'cache.log').read_text() if (stage/'cache.log').exists() else ''
    if 'CACHE COMPLETE' in log:break
    time.sleep(2)
else:raise RuntimeError('cache trials timed out')
checks=json.loads((stage/'cache-verdict.json').read_text())
assert checks.get('CacheReference')==dict(c1=True,c32=True), 'cache control changed output'

def metrics(label):
    file=stage/label/'perf.json'
    if not file.exists():return None
    rows=json.loads(file.read_text())[1:]
    return [statistics.median(row[key] for row in rows) for key in ['first_ms','mean_rtf','throughput']]

references=[metrics('Reference'),metrics('CacheReference')]
rank=[]
for label,policy in [('CacheStreaming','streaming'),('CacheL2','l2')]:
    measured=metrics(label)
    if not measured or checks.get(label)!=dict(c1=True,c32=True):continue
    gains=[[1-measured[0]/ref[0],1-measured[1]/ref[1],measured[2]/ref[2]-1] for ref in references]
    conservative=[min(row[i] for row in gains) for i in range(3)]
    if min(conservative)>-.03 and max(conservative)>.005:rank.append((max(conservative),label,policy))
if not rank:
    print('NO ADDITIONAL REPEATABLE CACHE GAIN',flush=True)
    raise SystemExit()
rank.sort(reverse=True)
_,winner_label,policy=rank[0]
(stage/'cache-confirm-choice.json').write_text(json.dumps(dict(label=winner_label,policy=policy),indent=2))
source=(stage/'cache_trials.py').read_text().split('checks={}')[0]
exec(compile(source,'cache-confirmation-setup','exec'))
helper=(stage/'confirm_next.py').read_text()
helper=helper[helper.index('holdout_inputs='):helper.index("for label,choice in [('ConfirmBaseline'")]
helper=helper.replace('ConfirmBaseline','CacheConfirmBaseline').replace('ConfirmCandidate','CacheConfirmCandidate')
exec(compile(helper,'cache-confirmation-helpers','exec'))
for label,mode in [('CacheConfirmBaseline',None),('CacheConfirmCandidate',policy)]:
    override=(original_kernel,cache_kernel(mode)) if mode else None
    name=create_next(label,None,kernel_override=override)
    with serve(name):
        validate(label)
        assert all(compare('Reference',label).values()), 'cache confirmation changed output'
        holdout(label)
        for i in range(4):call(i,True)
        sustained(label)
print('CACHE CONFIRM COMPLETE',flush=True)
