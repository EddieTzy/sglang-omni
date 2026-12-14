"""Independently restart finalists and run longer sustained C32 windows."""
from pathlib import Path
import concurrent.futures as futures
import json
import statistics
import subprocess
import time

root=Path('/home/tzy/drama3-profile-dec13/moe-dec14')
for _ in range(1800):
    text=(root/'service.log').read_text() if (root/'service.log').exists() else ''
    if 'SERVICE COMPLETE' in text:break
    if (root/'pipeline.log').exists() and 'CalledProcessError' in (root/'pipeline.log').read_text():
        raise RuntimeError('previous stage failed')
    time.sleep(2)
else:raise RuntimeError('service sweep timeout')

def metric(label):
    p=root/label/'perf.json'
    if not p.exists():return None
    rows=json.loads(p.read_text())[1:]
    return [statistics.median(r[key] for r in rows) for key in ('first_ms','mean_rtf','throughput')]

checks=json.loads((root/'service-verdict.json').read_text())
if checks.get('A2')!={'c1':True,'c32':True}:raise RuntimeError('original restart changed output')
refs=[metric('A'),metric('A2')]
choices=json.loads((root/'shortlist.json').read_text())
winners=[]
for i,choice in enumerate(choices):
    label=f'B{i+1}';candidate=metric(label)
    if not candidate or checks.get(label)!={'c1':True,'c32':True}:continue
    gains=[[1-candidate[0]/ref[0],1-candidate[1]/ref[1],candidate[2]/ref[2]-1] for ref in refs]
    conservative=[min(g[i] for g in gains) for i in range(3)]
    if min(conservative)>-.03 and max(conservative)>.005:winners.append((max(conservative),choice,label))
if not winners:
    print('NO STABLE SCREENING WINNER',flush=True)
    raise SystemExit()
winners.sort(key=lambda x:x[0],reverse=True)
winner=winners[0][1]
(root/'confirm-choice.json').write_text(json.dumps(winner,indent=2))

source=(root/'service.py').read_text().split('checks={}')[0]
exec(compile(source,'confirmation-setup','exec'))
holdout_inputs=json.loads((root/'c1-c32-exact-fusion-v1/holdout-inputs.json').read_text())
def holdout(label):
    original_work=dict(work)
    dest=out/label
    (dest/'armed').touch()
    rows=[]
    try:
        for item in holdout_inputs:
            reference=Path('/home/tzy/drama3-runtime')/item['reference'].lstrip('/')
            assert sha(reference.read_bytes())==item['sha256']
            work.update(texts=[item['text']]*4,reference=item['reference'],transcript=item['transcript'])
            row,pcm=call(0,True)
            shape,dtype,codes=npy(dest/(row['rid']+'.npy'))
            rows.append(dict(shape=list(shape),dtype=dtype,codes=sha(codes),pcm=sha(pcm)))
        (dest/'holdout.json').write_text(json.dumps(rows))
    finally:
        work.clear();work.update(original_work)
        (dest/'armed').unlink(missing_ok=True)
    if label=='ConfirmB':
        before=json.loads((out/'ConfirmA'/'holdout.json').read_text())
        same=rows==before
        (out/'holdout-verdict.json').write_text(json.dumps(dict(equal=same,count=len(rows))))
        if not same:raise RuntimeError('additional text/reference exactness failed')
    print('HOLDOUT',label,len(rows),'complete',flush=True)

def sustained(label):
    rounds=[]
    with futures.ThreadPoolExecutor(32) as pool:
        for repeat in range(3):
            try:
                telemetry=docker('exec','drama3-moe14-'+label.lower(),'nvidia-smi',
                    '--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw','--format=csv,noheader')
            except subprocess.CalledProcessError:
                telemetry='unavailable'
            serial=[call(i,True)[0] for i in range(24)]
            start=time.perf_counter()
            batch=list(pool.map(lambda i:call(i,False)[0],range(320)))
            wall=time.perf_counter()-start
            row=dict(repeat=repeat,telemetry=telemetry,stream=serial,batch=batch,wall_s=wall,
                     first_ms=statistics.median(r['first_ms'] for r in serial),
                     mean_rtf=statistics.mean(r['rtf'] for r in serial),
                     throughput=sum(r['audio_s'] for r in batch)/wall,
                     c32_mean_rtf=statistics.mean(r['rtf'] for r in batch))
            rounds.append(row)
            (out/label/'sustained.json').write_text(json.dumps(rounds))
            print('SUSTAINED',label,repeat,row['first_ms'],row['mean_rtf'],row['throughput'],flush=True)

for label,choice in [('ConfirmA',None),('ConfirmB',winner)]:
    completed=out/label/'sustained.json'
    if label=='ConfirmA' and completed.exists() and len(json.loads(completed.read_text()))==3:
        control=json.loads((out/'A-ConfirmA.json').read_text())
        assert control['c32_layout_equal'] and all(row['same_codes'] and row['same_pcm'] for mode in ['c1','c32'] for row in control[mode])
        print('Reusing completed independent original confirmation',flush=True)
        continue
    name=create(label,patches(choice,label) if choice else [])
    old_layout=out/label/'layout.log'
    if old_layout.exists():old_layout.rename(out/label/('layout-previous-'+str(time.time_ns())+'.log'))
    with serve(name):
        validate(label)
        ok=compare('A',label)
        if not all(ok.values()):raise RuntimeError('confirmation exactness failed '+label)
        holdout(label)
        # Warm the natural scheduling path once before longer timing windows.
        for i in range(4):call(i,True)
        sustained(label)
print('CONFIRM COMPLETE',flush=True)
