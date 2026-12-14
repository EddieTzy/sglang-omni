"""Capture fresh single-GPU timelines after all unprofiled A/B timings finish."""
from pathlib import Path
import json
import subprocess
import time
import urllib.request

stage=Path('/home/tzy/drama3-profile-dec13/moe-continuation')
for _ in range(2400):
    text=(stage/'confirm.log').read_text() if (stage/'confirm.log').exists() else ''
    if 'CONFIRM COMPLETE' in text or 'NO ADDITIONAL REPEATABLE SCREENING GAIN' in text:break
    if 'Traceback' in text:raise RuntimeError('confirmation failed before profiling')
    time.sleep(2)
else:raise RuntimeError('confirmation wait timed out')
source=(stage/'service_next.py').read_text().split('plan=[')[0]
exec(compile(source,'post-measurement-profiling-setup','exec'))
name='drama3-moe-next-reference2'

def control(endpoint,body):
    request=urllib.request.Request(url+endpoint,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    return urllib.request.urlopen(request,timeout=300).read()
def start_trace(run):
    control('/start_profile',dict(run_id=run,trace_path_template='/profiles/'+run+'/{stage}',
        event_dir='/profiles/'+run+'/events',enable_torch=True,event_buffer_capacity=50000))
def stop_trace(run):control('/stop_profile',dict(run_id=run))

record=dict(container=name)
with serve(name):
    for i in range(4):call(i,True)
    run='moe-continuation-final-c1'
    start_trace(run)
    try:
        call(0,True);call(1,True)
    finally:stop_trace(run)
    record['c1_run']=run
(out/'profile-health.json').write_text(json.dumps(record,indent=2))
directory=root/'profiles'/run
subprocess.run(['sudo','-n','python3',str(out/'analyze_profile.py'),str(directory)],check=True)
summary=root/('torch-analysis-'+run+'.json')
data=json.loads(summary.read_text())
assert any(row['kernel_count']>0 and row['file'].startswith('tts_engine') for row in data), 'empty TTS kernel trace'
(out/'profile-c1-summary.json').write_bytes(summary.read_bytes())
# Each worker uses its first profiler session. C32 starts recording before the wave.
subprocess.run(['python3',str(out/'profile_c32_fresh.py')],check=True)
print('PROFILE COMPLETE',flush=True)
