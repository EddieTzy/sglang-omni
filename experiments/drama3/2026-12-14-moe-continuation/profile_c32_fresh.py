"""Capture C32 in a fresh worker's first profiler session, before submitting requests."""
from pathlib import Path
import concurrent.futures as futures
import json
import subprocess
import time
import urllib.request

stage=Path('/home/tzy/drama3-profile-dec13/moe-continuation')
source=(stage/'service_next.py').read_text().split('plan=[')[0]
exec(compile(source,'fresh-c32-profile-setup','exec'))
run='moe-continuation-c32-fresh'

def control(endpoint,body):
    request=urllib.request.Request(url+endpoint,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    return urllib.request.urlopen(request,timeout=300).read()
def health():return json.load(urllib.request.urlopen(url+'/health',timeout=5))

record=dict(run=run,container='drama3-moe-next-reference2',mode='fresh worker, complete 32-request wave')
with serve(record['container']):
    for i in range(4):call(i,True)
    control('/start_profile',dict(run_id=run,trace_path_template='/profiles/'+run+'/{stage}',
        event_dir='/profiles/'+run+'/events',enable_torch=True,event_buffer_capacity=50000))
    original_texts=work['texts']
    work['texts']=[value+' '+value for value in original_texts]
    try:
        with futures.ThreadPoolExecutor(32) as pool:
            pending=[pool.submit(call,i,False) for i in range(32)]
            time.sleep(.4)
            record['early_wave']=health()
            record['pcm_bytes']=[len(future.result()[1]) for future in pending]
            record['after_wave']=health()
    finally:
        work['texts']=original_texts
        control('/stop_profile',dict(run_id=run))
(out/'profile-c32-fresh-health.json').write_text(json.dumps(record,indent=2))
directory=root/'profiles'/run
assert list(directory.glob('tts_engine*.trace.json.gz'))
subprocess.run(['sudo','-n','python3',str(root/'moe-continuation/analyze_profile.py'),str(directory)],check=True)
summary=root/('torch-analysis-'+run+'.json')
rows=json.loads(summary.read_text())
assert any(row['file'].startswith('tts_engine') and row['kernel_count']>0 for row in rows)
(out/'profile-c32-summary.json').write_bytes(summary.read_bytes())
print('C32 PROFILE COMPLETE',flush=True)
