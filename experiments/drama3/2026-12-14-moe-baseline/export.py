"""Export only the configuration patch verified by independent service trials."""
from pathlib import Path
import json
import statistics

local=Path(__file__).resolve().parent
root=local/'results'
choice=json.loads((root/'confirm-choice.json').read_text())
holdout=json.loads((root/'holdout-verdict.json').read_text())
assert holdout==dict(equal=True,count=8)
for label in ['ConfirmA','ConfirmB']:
    check=json.loads((root/('A-'+label+'.json')).read_text())
    assert check['c32_layout_equal']
    assert all(row['same_codes'] and row['same_pcm'] for mode in ['c1','c32'] for row in check[mode])
    rows=json.loads((root/label/'sustained.json').read_text())
    assert len(rows)==3

def values(label):
    data=json.loads((root/label/'sustained.json').read_text())
    return {key:statistics.median(row[key] for row in data) for key in ['first_ms','mean_rtf','throughput','c32_mean_rtf']}

before,after=values('ConfirmA'),values('ConfirmB')
assert after['mean_rtf']<before['mean_rtf'] or after['throughput']>before['throughput']
patch=(root/'ConfirmB-config.patch').read_text()
patch=patch.replace('a/sgl-workspace/sglang/','a/').replace('b/sgl-workspace/sglang/','b/')
(local/'drama3-moe-sm120.patch').write_text(patch)
summary=dict(choice=choice,original=before,candidate=after,
    changes=dict(c1_first_percent=100*(after['first_ms']/before['first_ms']-1),
                 c1_rtf_percent=100*(after['mean_rtf']/before['mean_rtf']-1),
                 c32_rtf_percent=100*(after['c32_mean_rtf']/before['c32_mean_rtf']-1),
                 c32_throughput_percent=100*(after['throughput']/before['throughput']-1)))
(local/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
