"""Independently confirm a candidate against the frozen, already optimized baseline."""
from pathlib import Path
import concurrent.futures as futures
import json
import statistics
import subprocess
import time

stage=Path('/home/tzy/drama3-profile-dec13/moe-continuation')
for _ in range(2400):
    text=(stage/'service.log').read_text() if (stage/'service.log').exists() else ''
    if 'SERVICE COMPLETE' in text:break
    if 'Traceback' in text and not (stage/'service-verdict.json').exists():
        raise RuntimeError('reference startup failed')
    time.sleep(2)
else:raise RuntimeError('service trials timed out')
checks=json.loads((stage/'service-verdict.json').read_text())
assert checks.get('Reference2')==dict(c1=True,c32=True), 'reference restart changed output'

def metrics(label):
    file=stage/label/'perf.json'
    if not file.exists():return None
    rows=json.loads(file.read_text())[1:]
    return [statistics.median(row[key] for row in rows) for key in ['first_ms','mean_rtf','throughput']]

choices=dict(Up7=dict(up=dict(num_stages=7)),
             Up5Down2=dict(up=dict(num_stages=5),down=dict(num_stages=2)),Fusion=dict(fuse=True))
references=[metrics('Reference'),metrics('Reference2')]
rank=[]
for label,choice in choices.items():
    measured=metrics(label)
    if not measured or checks.get(label)!=dict(c1=True,c32=True):continue
    gains=[[1-measured[0]/reference[0],1-measured[1]/reference[1],measured[2]/reference[2]-1] for reference in references]
    conservative=[min(values[i] for values in gains) for i in range(3)]
    if min(conservative)>-.03 and max(conservative)>.005:rank.append((max(conservative),label,choice))
if not rank:
    print('NO ADDITIONAL REPEATABLE SCREENING GAIN',flush=True)
    raise SystemExit()
rank.sort(key=lambda item:item[0],reverse=True)
_,winner_label,winner=rank[0]
(stage/'confirm-choice.json').write_text(json.dumps(dict(label=winner_label,choice=winner),indent=2))
source=(stage/'service_next.py').read_text().split('plan=[')[0]
exec(compile(source,'continuation-confirmation-setup','exec'))
holdout_inputs=json.loads((root/'c1-c32-exact-fusion-v1/holdout-inputs.json').read_text())

def holdout(label):
    saved_work=dict(work)
    dest=out/label
    (dest/'armed').touch()
    rows=[]
    try:
        for item in holdout_inputs:
            reference=Path('/home/tzy/drama3-runtime')/item['reference'].lstrip('/')
            assert sha(reference.read_bytes())==item['sha256']
            work.update(texts=[item['text']]*4,reference=item['reference'],transcript=item['transcript'])
            record,pcm=call(0,True)
            shape,dtype,codes=npy(dest/(record['rid']+'.npy'))
            rows.append(dict(shape=list(shape),dtype=dtype,codes=sha(codes),pcm=sha(pcm)))
        (dest/'holdout.json').write_text(json.dumps(rows))
    finally:
        work.clear();work.update(saved_work)
        (dest/'armed').unlink(missing_ok=True)
    if label=='ConfirmCandidate':
        same=rows==json.loads((out/'ConfirmBaseline/holdout.json').read_text())
        (out/'holdout-verdict.json').write_text(json.dumps(dict(equal=same,count=len(rows))))
        assert same,'holdout codes or PCM changed'
    print('HOLDOUT',label,len(rows),'passed',flush=True)

def sustained(label):
    rounds=[]
    with futures.ThreadPoolExecutor(32) as pool:
        for repeat in range(3):
            serial=[call(i,True)[0] for i in range(24)]
            if repeat==0:
                list(pool.map(lambda i:call(i,False)[0],range(96)))
                print('C32 natural-arrival warmup complete',label,flush=True)
            start=time.perf_counter()
            batch=list(pool.map(lambda i:call(i,False)[0],range(320)))
            wall=time.perf_counter()-start
            row=dict(repeat=repeat,stream=serial,batch=batch,wall_s=wall,
                first_ms=statistics.median(item['first_ms'] for item in serial),
                mean_rtf=statistics.mean(item['rtf'] for item in serial),
                throughput=sum(item['audio_s'] for item in batch)/wall,
                c32_mean_rtf=statistics.mean(item['rtf'] for item in batch))
            rounds.append(row)
            (out/label/'sustained.json').write_text(json.dumps(rounds))
            print('SUSTAINED',label,repeat,row['first_ms'],row['mean_rtf'],row['throughput'],flush=True)

for label,choice in [('ConfirmBaseline',None),('ConfirmCandidate',winner)]:
    name=create_next(label,choice)
    with serve(name):
        validate(label)
        verdict=compare('Reference',label)
        assert all(verdict.values()),'codes or PCM changed on restart'
        holdout(label)
        for i in range(4):call(i,True)
        sustained(label)
print('CONFIRM COMPLETE',flush=True)
