from pathlib import Path
import json, statistics, subprocess, time
stage=Path('/home/tzy/drama3-profile-dec13/moe-continuation')
setup=(stage/'service_next.py').read_text().split('plan=[')[0]
setup=setup.replace("binds['/verify']=","binds[scheduler_path]=str(scheduler_file)+':'+scheduler_path+':ro'\n    binds['/verify']=")
setup=setup.replace("exec(compile(source,", "source=source.replace("+repr("work['texts'][i%4]")+", "+repr("work['texts'][(i%10 if slot else i)%4]")+")"+chr(10)+"exec(compile(source,")
cfg_name='E=256,N=512,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8,block_shape=[128, 128].json'
cfg_dir=stage/'pr4715'
cfg_file=cfg_dir/'configs'/'triton_3_8_0'/cfg_name
cfg_file.parent.mkdir(parents=True,exist_ok=True)
cfg_file.write_bytes((stage/'pr4715.json').read_bytes())
marker="    host['Binds']=list(binds.values())"
assert setup.count(marker)==1
setup=setup.replace(marker,'''    config['Env']=[v for v in config['Env'] if not v.startswith('SGLANG_MOE_CONFIG_DIR=')]
    if choice is None:
        binds['/pr4715']=str(cfg_dir)+':/pr4715:ro'
        config['Env'].append('SGLANG_MOE_CONFIG_DIR=/pr4715')
''' + marker)
exec(setup)
scheduler_path='/opt/sglang-omni/sglang_omni/scheduling/omni_scheduler.py'
mounts=json.loads(docker('inspect',base))[0]['Mounts']
scheduler=Path(next(m['Source'] for m in mounts if m['Destination']==scheduler_path)).read_text()
a=scheduler.index('        if self.waiting_queue and self.waiting_queue[0].rid.startswith("qa32-")')
b=scheduler.index('        for attempt in range',a)
scheduler=scheduler[:a]+"""        if self.waiting_queue and self.waiting_queue[0].rid.startswith("qa32-"):
            group = int(self.waiting_queue[0].rid[-2:]) // 10
            expected = 4 if group < 2 else 8
            if group != getattr(self, "_matrix_group", -1):
                if len(self.waiting_queue) < expected:
                    return None
                assert len(self.waiting_queue) == expected
                self.waiting_queue.reorder(sorted(self.waiting_queue, key=lambda req: req.rid))
                self._matrix_group = group
""" + scheduler[b:]
scheduler_file=stage/'pr4715_scheduler.py'
compile(scheduler,scheduler_path,'exec')
scheduler_file.write_text(scheduler)
four_stage=baseline_source
template=base
base='drama3-moe-verify-ref1'
baseline_source=dtar(fused_path)
base=template
assert sha(baseline_source.encode())=='54f69f48fcf67526b5579c70dd69be562ea5beb5159361550c60b04c5f3a6c34'
def candidate_source(choice):
    return four_stage
modes=[(1,True),(1,False),(4,True),(4,False),(8,True),(8,False)]
def key(c,s):return f'C{c}-'+('PCM' if s else 'WAV')
def run_wave(pool,c,s,n,verify=False):
    offset={(4,True):0,(4,False):10,(8,True):20,(8,False):30}.get((c,s),0) if verify else 0
    def request(i):
        r,pcm=call(i+offset,s,verify and c>1)
        if verify:
            shape,dtype,codes=npy(dest/(r['rid']+'.npy'))
            return dict(shape=list(shape),dtype=dtype,codes=sha(codes),pcm=sha(pcm))
        return r
    t=time.perf_counter()
    values=list(map(request,range(n))) if c==1 else list(pool.map(request,range(n)))
    elapsed=time.perf_counter()-t
    if verify:return values
    return dict(n=n,wall=elapsed,requests=values,first_ms=statistics.median(r['first_ms'] for r in values) if s else None,
        complete_ms=1000*statistics.median(r['rtf']*r['audio_s'] for r in values),
        rtf=statistics.mean(r['rtf'] for r in values),throughput=sum(r['audio_s'] for r in values)/elapsed)

for label in ['PR4715First','PR4715Four','PR4715Last']:
    assert not docker('ps','-q')
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
    print('Starting',label,flush=True)
    dest=stage/label
    name=create_next(label,{} if label=='PR4715Four' else None)
    expected=four_stage if label=='PR4715Four' else baseline_source
    with serve(name),cf.ThreadPoolExecutor(4) as four,cf.ThreadPoolExecutor(8) as eight:
        actual=docker('exec',name,'sha256sum',fused_path).split()[0]
        assert actual==sha(expected.encode())
        print('verified',label,actual,flush=True)
        logs=subprocess.run(['sudo','-n','docker','logs',name],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,check=True).stdout
        lines=[v for v in logs.splitlines() if 'Using MoE kernel config from /pr4715/' in v or 'MoE14 m16n64s4 active' in v]
        print('CONFIG',lines[:2],flush=True)
        if label=='PR4715Four':
            assert any('MoE14 m16n64s4 active' in v for v in lines)
        else:
            assert any(cfg_name in v for v in lines)
        (dest/'armed').touch()
        try:
            samples={}
            for c,s in modes:
                samples[key(c,s)]=run_wave(four if c==4 else eight,c,s,8 if c==1 else c,True)
                print('Captured',label,key(c,s),flush=True)
        finally:(dest/'armed').unlink(missing_ok=True)
        (dest/'matrix-exact.json').write_text(json.dumps(samples,indent=2))
        layout=(dest/'layout.log').read_text().splitlines()
        for start in (0,10,20,30):
            first=next(line for line in layout if f'qa32-{start:02}' in line)
            assert first.split(':',1)[1].split(',')==[f'qa32-{i:02}' for i in range(start,start+(4 if start<20 else 8))]
        if label!='PR4715First':
            ref=stage/'PR4715First'
            before=json.loads((ref/'matrix-exact.json').read_text())
            layout_ok=layout==(ref/'layout.log').read_text().splitlines()
            for name,rows in samples.items():
                print('exact',name,sum(a==b for a,b in zip(rows,before[name],strict=True)),len(rows),flush=True)
            if not layout_ok or samples!=before:
                print('Mismatch',label,layout_ok,flush=True)
                continue
        print('Prior baseline exact:',samples==json.loads((stage/'MatrixB148Base/matrix-exact.json').read_text()),flush=True)
        results=[]
        for rep in range(4):
            row={}
            for c,s in (modes if rep%2==0 else modes[::-1]):
                row[key(c,s)]=run_wave(four if c==4 else eight,c,s,{1:12,4:24,8:48}[c])
                print(label,rep,key(c,s),{k:v for k,v in row[key(c,s)].items() if k!='requests'},flush=True)
            results.append(row)
            (dest/'matrix-perf.json').write_text(json.dumps(results,indent=2))
print('MATRIX COMPLETE',flush=True)
