"""Original-sampler A/B on C1 and C32. Validation batches are held and ordered; timing uses normal scheduling."""
import array
import ast
import collections
import concurrent.futures as cf
import contextlib
import difflib
import hashlib
import io
import json
import os
import statistics
import subprocess
import tarfile
import time
import urllib.request
import wave
from pathlib import Path

root = Path('/home/tzy/drama3-profile-dec13')
out = root/'c1-c32-exact-fusion-v1'
out.mkdir(exist_ok=True)
base = 'drama3-moe-verify-ref1'
previous = 'drama3-profile-dec13-head'
url = 'http://127.0.0.1:18080'
work = json.loads((root/'workload.json').read_text())
sha = lambda b: hashlib.sha256(b).hexdigest()
def docker(*args):
    return subprocess.check_output(['sudo','-n','docker',*args],text=True).strip()
def log(*args):print(*args,flush=True)
def dtar(filename):
    data=subprocess.check_output(['sudo','-n','docker','cp',base+':'+filename,'-'])
    with tarfile.open(fileobj=io.BytesIO(data),mode='r:') as t:return t.extractfile(t.next()).read().decode()
def mount_source(path,name,change):
    orig=dtar(path)
    edit=change(orig)
    assert edit!=orig
    compile(edit,path,'exec')
    file=out/(name+'.py');file.write_text(edit)
    patch=''.join(difflib.unified_diff(orig.splitlines(True),edit.splitlines(True),fromfile='a/'+path.lstrip('/'),tofile='b/'+path.lstrip('/')))
    (out/(name+'.patch')).write_text(patch)
    return str(file)+':'+path+':ro'
def substitute(s,key,value):
    assert s.count(key)==1,key
    return s.replace(key,value)
def stable_id(s):
    marker='        request_id = f"speech-{uuid.uuid4()}"'
    return substitute(s,marker,marker+'''
        debug_slot = request.headers.get("X-Exact-Slot", "")
        if debug_slot.isdigit() and len(debug_slot) == 2:
            request_id = "qa32-" + debug_slot''')
def stable_layout(s):
    marker='        """Keep batch ownership in Omni while borrowing native batch selection."""'
    s=substitute(s,marker,marker+'''
        if self.waiting_queue and self.waiting_queue[0].rid.startswith("qa32-") and not getattr(self, "_qa32_started", False):
            if len(self.waiting_queue) < 32:
                return None
            assert len(self.waiting_queue) == 32
            self.waiting_queue.reorder(sorted(self.waiting_queue, key=lambda req: req.rid))
            self._qa32_started = True''')
    marker='        del pp_proxy_tensors\n        self.emit_prefill_start_for_batch(batch)'
    return substitute(s,marker,'''        del pp_proxy_tensors
        if batch.reqs and batch.reqs[0].rid.startswith("qa32-"):
            with open("/verify/layout.log","a") as f:
                f.write(str(batch.forward_mode) + ":" + ",".join(req.rid for req in batch.reqs) + "\\n")
        self.emit_prefill_start_for_batch(batch)''')
def fuse(s):
    key='    if not fuse_swiglu_interleaved:\n        intermediate_cache2 = ('
    s=substitute(s,key,'''    use_dense_fp8 = (
        _is_cuda and not filter_expert and not down_moe_use_tma
        and not fuse_swiglu_interleaved and not is_batch_invariant_mode_enabled()
        and activation == "silu" and is_gated and hidden_states.dtype == torch.bfloat16
        and N == 1024 and hidden_states.shape[-1] == 2048 and E == 256 and topk == 8
        and use_fp8_w8a8 and block_shape is not None and tuple(block_shape) == (128, 128)
        and (w2_block_shape is None or tuple(w2_block_shape) == (128, 128))
        and a2_scale is None and gemm1_limit is None and gemm1_alpha is None
        and swiglu_limit is None and hooks is None and not no_combine
    )
'''+key)
    s=substitute(s,'            if use_native_fused_fp8_tail\n','            if use_native_fused_fp8_tail or use_dense_fp8\n')
    k='        elif use_native_fused_fp8_tail:\n'
    return substitute(s,k,'''        elif use_dense_fp8:
            intermediate_cache2, a2_scale = per_token_group_quant(
                intermediate_cache1.view(-1, N), group_size=128,
                fuse_silu_and_mul=True, silu_and_mul_mode="dense",
            )
'''+k)
common=[mount_source('/opt/sglang-omni/sglang_omni/serve/openai_api.py','stable_id',stable_id),
        mount_source('/opt/sglang-omni/sglang_omni/scheduling/omni_scheduler.py','stable_layout',stable_layout)]
fusion=mount_source('/sgl-workspace/sglang/python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py','dense-fusion',fuse)
def create(label,extra):
    dest=out/label;dest.mkdir(exist_ok=True)
    name='drama3-exact2-'+label.lower()
    if name in docker('ps','-a','--format','{{.Names}}').splitlines():return name
    orig=json.loads(docker('inspect',base))[0]
    cfg=dict(orig['Config'],Image=orig['Image'],Hostname='')
    host=dict(orig['HostConfig'])
    host['Binds']=[x for x in host['Binds'] if not x.endswith(':/verify')]+[str(dest)+':/verify',*common,*extra]
    body=json.dumps(dict(**cfg,HostConfig=host)).encode()
    subprocess.run(['sudo','-n','curl','-fsS','--unix-socket','/var/run/docker.sock','-H','Content-Type: application/json','--data-binary','@-','http://localhost/containers/create?name='+name],input=body,stdout=subprocess.DEVNULL,check=True)
    return name
@contextlib.contextmanager
def serve(name):
    docker('start',name)
    try:
        for i in range(240):
            try:
                if json.load(urllib.request.urlopen(url+'/health',timeout=3))['running']:break
            except (OSError,ValueError):pass
            if i%4==0 and docker('inspect','-f','{{.State.Status}}',name)=='exited':
                raise RuntimeError('container exited during startup '+name)
            if i%30==0:log('Loading',name,i*2)
            time.sleep(2)
        else:raise RuntimeError('startup timeout '+name)
        yield
    finally:docker('stop','-t','20',name)
def call(i,stream,slot=False):
    body=dict(input=work['texts'][i%4],model='fishaudio/drama-3',stream=stream,response_format='pcm' if stream else 'wav',
              references=[dict(audio_path=work['reference'],text=work['transcript'])])
    headers={'Content-Type':'application/json'}
    if slot:headers['X-Exact-Slot']=f'{i:02}'
    t=time.perf_counter();first=None
    with urllib.request.urlopen(urllib.request.Request(url+'/v1/audio/speech',data=json.dumps(body).encode(),headers=headers),timeout=180) as res:
        rid=res.headers['X-Request-Id']
        if stream:
            parts=[]
            while chunk:=res.read(4096):
                parts.append(chunk)
                if first is None:
                    samples=array.array('h',chunk)
                    if sum(abs(v) for v in samples)/len(samples)>20:first=time.perf_counter()-t
            wall=time.perf_counter()-t
            pcm=b''.join(parts)
        else:
            blob=res.read();wall=time.perf_counter()-t
            with wave.open(io.BytesIO(blob)) as w:
                assert (w.getframerate(),w.getsampwidth(),w.getnchannels())==(44100,2,1)
                pcm=w.readframes(w.getnframes())
    if slot:assert rid==f'qa32-{i:02}'
    assert len(pcm)>0 and len(pcm)%2==0
    if stream:assert first is not None
    return dict(i=i,rid=rid,hash=sha(pcm),audio_s=len(pcm)/88200,rtf=wall/(len(pcm)/88200),first_ms=first*1000 if first else None),pcm
def npy(p):
    data=p.read_bytes();n=2 if data[6]==1 else 4;off=8+n+int.from_bytes(data[8:8+n],'little')
    hdr=ast.literal_eval(data[8+n:off].decode().strip());assert not hdr['fortran_order']
    return hdr['shape'],hdr['descr'],data[off:]
def validate(label):
    dest=out/label;(dest/'armed').touch()
    def save(pair):
        r,pcm=pair
        path=dest/(r['rid']+'.npy');sh,dt,codes=npy(path)
        (dest/(r['rid']+'.pcm')).write_bytes(pcm)
        return dict(r,shape=sh,dtype=dt,codes=sha(codes))
    try:
        serial=[save(call(i,s)) for i,s in [(0,False)]*5+[(i,s) for s in (False,True) for i in range(8)]]
        with cf.ThreadPoolExecutor(32) as pool:
            batch=[save(x) for x in pool.map(lambda i:call(i,False,True),range(32))]
        (dest/'exact.json').write_text(json.dumps(dict(c1=serial,c32=batch)))
        log(label,'exact inputs complete')
    finally:(dest/'armed').unlink(missing_ok=True)
def numdiff(x,y,width,cols,skip=False):
    for off in range(0,min(len(x),len(y)),width):
        col=(off//width)%cols
        if skip and col==0:continue
        if x[off:off+width]!=y[off:off+width]:
            return dict(position=off//width//cols,column=col,values=[int.from_bytes(z[off:off+width],'little',signed=True) for z in (x,y)])
    if len(x)!=len(y):return dict(first_missing=min(len(x),len(y))//width//cols)
def compare(a,b):
    aa,bb=[json.loads((out/x/'exact.json').read_text()) for x in (a,b)]
    la,lb=[(out/x/'layout.log').read_text().splitlines() for x in (a,b)]
    ordered=[f'qa32-{i:02}' for i in range(32)]
    layout=bool(la and lb and la==lb and la[0].split(':',1)[1].split(',')==ordered)
    report=dict(c32_layout_equal=layout,steps=[len(la),len(lb)])
    for mode in aa:
        rows=[]
        for i,(u,v) in enumerate(zip(aa[mode],bb[mode],strict=True)):
            assert u['i']==v['i']
            (sa,dt,x),(sb,db,y)=[npy((out/lab)/(r['rid']+'.npy')) for lab,r in ((a,u),(b,v))]
            assert dt==db and sa[1]==sb[1]
            raw=[((out/lab)/(r['rid']+'.pcm')).read_bytes() for lab,r in ((a,u),(b,v))]
            row=dict(index=i,frames=[sa[0],sb[0]],same_codes=(sa==sb and x==y),same_pcm=raw[0]==raw[1])
            if not row['same_codes']:row['first_acoustic_difference']=numdiff(x,y,int(dt[2:]),sa[1],True);row['first_frame_difference']=numdiff(x,y,int(dt[2:]),sa[1])
            if not row['same_pcm']:row['first_pcm_difference']=numdiff(*raw,2,1)
            rows.append(row)
        report[mode]=rows
        log(a,b,mode,sum(r['same_codes'] and r['same_pcm'] for r in rows),'/',len(rows),'layout',layout)
    (out/(a+'-'+b+'.json')).write_text(json.dumps(report,indent=2))
    return {k:all(x['same_codes'] and x['same_pcm'] for x in report[k]) and (k=='c1' or layout) for k in ('c1','c32')}
def perf(label,modes):
    if not any(modes.values()):return
    rows=[]
    with cf.ThreadPoolExecutor(32) as pool:
        for rep in range(4):
            group=dict(rep=rep)
            if modes['c1']:
                samples=[call(i,True)[0] for i in range(12)]
                group.update(stream=samples,first_ms=statistics.median(r['first_ms'] for r in samples),mean_rtf=statistics.mean(r['rtf'] for r in samples))
            if modes['c32']:
                t=time.perf_counter()
                batch=list(pool.map(lambda i:call(i,False)[0],range(96)))
                group.update(batch=batch,throughput=sum(r['audio_s'] for r in batch)/(time.perf_counter()-t))
            rows.append(group)
            log(label,rep,group.get('first_ms'),group.get('mean_rtf'),group.get('throughput'))
    (out/label/'perf.json').write_text(json.dumps(rows))
assert docker('ps','--format','{{.Names}}')==previous
assert json.load(urllib.request.urlopen(url+'/health',timeout=4))['total_requests']==0
names={l:create(l,[fusion] if l=='B' else []) for l in ('A','B','A2')}
docker('stop','-t','20',previous)
try:
    with serve(names['A']):validate('A')
    with serve(names['B']):
        validate('B'); passed=compare('A','B');perf('B',passed)
    with serve(names['A2']):
        validate('A2');stable=compare('A','A2');perf('A2',{k:v and stable[k] for k,v in passed.items()})
    (out/'verdict.json').write_text(json.dumps(dict(candidate=passed,original=stable)))
finally:
    docker('start',previous)
log('COMPLETE')
