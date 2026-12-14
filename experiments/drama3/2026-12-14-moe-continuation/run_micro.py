"""Run the next isolated expert sweep on an otherwise idle GPU."""
from pathlib import Path
import subprocess

root=Path('/home/tzy/drama3-profile-dec13')
work=root/'moe-continuation'
assert not subprocess.check_output(['sudo','-n','docker','ps','-q']).strip()
image=subprocess.check_output(['sudo','-n','docker','inspect','-f','{{.Image}}','drama3-moe14-confirmb'],text=True).strip()
subprocess.run(['sudo','-n','docker','run','--rm','--name','drama3-moe-next-micro','--gpus','all','--ipc','host',
    '--entrypoint','/bin/bash',
    '-v',str(root/'baseline-code')+':/opt/sglang-omni:ro',
    '-v',str(root/'moe-dec14')+':/prior:ro',
    '-v',str(root/'moe-dec14/CaptureReal')+':/captures:ro',
    '-v',str(work)+':/verify',image,'-lc',
    'export PYTHONPATH=/opt/sglang-omni:/sgl-workspace/sglang/python; python3 -u /verify/micro_next.py'],check=True)
