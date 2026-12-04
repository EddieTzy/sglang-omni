"""Measure segment-wise CAM++ gating with official loaded weights and speech."""
import json
import statistics
import time
import wave
from pathlib import Path

import torch
import torch.nn.functional as F
from sglang_omni.models.firered_tts3.campp import CAMLayer, CamppEmbedding

def grouped(self, x):
    y = self.linear_local(x)
    segment_frames = 100
    pooled = F.avg_pool1d(x, segment_frames, stride=segment_frames, ceil_mode=True)
    context = x.mean(-1, keepdim=True) + pooled
    weights = self.sigmoid(self.linear2(self.relu(self.linear1(context))))
    if weights.shape[-1] > 1:
        weights = weights.repeat_interleave(segment_frames, dim=-1)[..., :x.shape[-1]]
    return y * weights

model = CamppEmbedding().eval()
state = torch.load("/work/firered/campp/campplus_voxceleb.bin", weights_only=True, map_location="cpu")
model.model.load_state_dict(state, strict=True)
model.cuda()
base = CAMLayer.forward
with wave.open("/data/results/smoke.wav") as f:
    assert f.getsampwidth() == 2
    sr = f.getframerate()
    signal = torch.frombuffer(bytearray(f.readframes(f.getnframes())),dtype=torch.int16)
    signal = signal.view(-1, f.getnchannels())[:,0].unsqueeze(0).float()/32768

@torch.inference_mode()
def run():
    for seconds in (1,6,30):
        size = seconds*sr
        audio = signal.repeat(1, 1+size//signal.shape[1])[:,:size]
        outputs=[]
        for impl in (base,grouped):
            CAMLayer.forward=impl
            for _ in range(4):
                output=model(audio,sr)
            outputs.append(output.clone())
        a,b=outputs
        assert a.isfinite().all() and b.isfinite().all()
        samples=[[],[]]
        for order in [(0,1),(1,0)]*4:
            for arm in order:
                CAMLayer.forward=(base,grouped)[arm]
                torch.cuda.synchronize()
                start=time.perf_counter()
                for _ in range(8):
                    model(audio,sr)
                torch.cuda.synchronize()
                samples[arm].append((time.perf_counter()-start)*125)
        print(json.dumps(dict(seconds=seconds,ms=samples,max_abs=(a-b).abs().max().item(),
                cosine=F.cosine_similarity(a.double(),b.double()).item(),exact=torch.equal(a,b))),flush=True)
run()
