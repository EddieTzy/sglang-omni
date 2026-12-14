"""Select a finalist only if improvement holds against both controls."""
from pathlib import Path
import json,statistics,time,subprocess,concurrent.futures as futures
stage=Path('/home/tzy/drama3-profile-dec13/moe-continuation')
for _ in range(1800):
    if (stage/'grouped_perf.log').read_text().rstrip().endswith('DONE'):break
    time.sleep(2)
else:raise RuntimeError("sweep timeout")
exec((stage/'grouped_experiment.py').read_text().split('for label in sys.argv')[0])
def measures(label):
    data=json.loads((stage/label/'perf.json').read_text())[1:]
    return [statistics.median(r[k] for r in data) for k in ['first_ms','mean_rtf','throughput']]
controls=[measures(k) for k in ['GroupedBase','GroupedBaseEnd']]
rank=[]
for label in ['Grouped','Persistent','Persistent2']:
    if not (stage/label/'perf.json').exists():continue
    candidate=measures(label)
    gains=[[1-candidate[0]/v[0],1-candidate[1]/v[1],candidate[2]/v[2]-1] for v in controls]
    conservative=[min(pair) for pair in zip(*gains)]
    print(label,conservative,flush=True)
    if max(conservative)>.005 and min(conservative)>-.03:
        rank.append((max(conservative),label))
if not rank:
    print("No consistent gain",flush=True)
    raise SystemExit()
winner=max(rank)[1]
helper=(stage/'confirm_next.py').read_text()
helper=helper[helper.index('holdout_inputs='):helper.index("for label,choice in [('ConfirmBaseline'")]
helper=helper.replace('ConfirmBaseline','GroupConfirmBaseline').replace('ConfirmCandidate','GroupConfirmCandidate').replace('holdout-verdict.json','group-holdout-verdict.json')
exec(helper)
for label,override in [('GroupConfirmBaseline',None),('GroupConfirmCandidate',(original,transform(winner)))]:
    with serve(create_next(label,None,override)):
        validate(label)
        assert all(compare('GroupedBase',label).values())
        holdout(label)
        for i in range(4):call(i,True)
        sustained(label)
print('Confirmed',winner,flush=True)
