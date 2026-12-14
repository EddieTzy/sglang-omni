from pathlib import Path
import subprocess,time
d=Path('/home/tzy/drama3-profile-dec13/moe-continuation')
while 'DONE' not in (d/'grouped_base.log').read_text():
    if 'Traceback' in (d/'grouped_base.log').read_text():raise RuntimeError('baseline failed')
    time.sleep(2)
exec((d/'grouped_experiment.py').read_text().split('for label in sys.argv')[0])
for label in ['Grouped','Persistent','Persistent2']:
    (d/(label+'-kernel.py')).write_text(transform(label))
    image=docker('inspect','-f','{{.Image}}',base)
    ret=subprocess.run(['sudo','-n','docker','run','--rm','--gpus','all','--ipc','host',
        '-v',str(d)+':/verify','-v',str(root/'moe-dec14/CaptureReal')+':/captures:ro',
        '--entrypoint','python3',image,'/verify/grouped_micro.py',label])
    print(label,ret.returncode,flush=True)
