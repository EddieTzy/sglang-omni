from pathlib import Path
import json, time, statistics
import torch
from sglang_omni.models.firered_tts3.ref_encode import FireRedReferenceBundle, FireRedTTS3Config
from sglang_omni.models.firered_tts3.campp import CAMLayer
ns={}
exec(Path('/work/firered_gate.py').read_text().split('model = CamppEmbedding')[0],ns)
original=CAMLayer.forward
grouped=ns['grouped']
p='/work/firered'
bundle=FireRedReferenceBundle(p,FireRedTTS3Config.from_pretrained(p),'cuda')
root=Path('/data/build-source/docs/_static/audio')
for name in ['female-voice.wav','male-voice.wav','ref_voice.wav']:
    path=str(root/name)
    audio=bundle.normalize(path,None)
    refs=[]; times=[[],[]]
    for idx in [0,1,1,0]*5:
        CAMLayer.forward=(original,grouped)[idx]
        t=time.perf_counter()
        result=bundle.encode(path)
        times[idx].append(1000*(time.perf_counter()-t))
        if len(refs)<2:
            refs.append(result)
    a,b=refs
    print(json.dumps(dict(name=name,seconds=audio.numel()/bundle.sample_rate,ms=[x[2:] for x in times],median=[statistics.median(x[2:]) for x in times],latents_equal=torch.equal(a['prompt_latents'],b['prompt_latents']),speaker_cosine=torch.nn.functional.cosine_similarity(a['speaker_embedding'].reshape(1,-1).double(),b['speaker_embedding'].reshape(1,-1).double()).item())),flush=True)
    if name=='ref_voice.wav':
        for idx in (0,1):
            CAMLayer.forward=(original,grouped)[idx]
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                bundle.encode(path)
            prof.export_chrome_trace(f'/work/index-dec4/fire-{idx}.json.gz')
