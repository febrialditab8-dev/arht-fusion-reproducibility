# Operational correction for R4.2B Cell 1; restart after dependency installation.
import sys, subprocess, importlib.metadata as md
from google.colab import drive
drive.mount('/content/drive')
try:
    version=md.version('ultralytics')
except md.PackageNotFoundError:
    version=None
if version!='8.4.224':
    subprocess.check_call([sys.executable,'-m','pip','install','ultralytics==8.4.224'])
    raise SystemExit('Restart session and rerun Cell 1.')
import torch, torchvision, ultralytics
assert torch.cuda.is_available()
assert ultralytics.__version__=='8.4.224'
x=torch.ones((32,32),device='cuda');y=x@x;torch.cuda.synchronize();assert y[0,0].item()==32.
del x,y;torch.cuda.empty_cache()
print('R42B ENVIRONMENT PREFLIGHT PASS',torch.__version__,torch.cuda.get_device_name(0))
