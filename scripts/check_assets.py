"""Read-only SHA-256 check of nine checkpoints, three scalers and five dataset archives/files.
Usage: python scripts/check_assets.py --base /path/to/research/drive --out /tmp/asset_audit.csv
No file is uploaded or modified. A nonzero exit indicates a missing or mismatched asset.
"""
from pathlib import Path
import argparse,csv,hashlib,sys
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
rows=list(csv.DictReader((ROOT/'provenance/required_assets.csv').open()))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
for r in rows:
    path=a.base/r['relative_to_drive_base'];r['actual_sha256']=sha(path) if path.is_file() else ''
    r['status']='PASS' if r['actual_sha256']==r['expected_sha256'] else 'MISMATCH' if path.is_file() else 'MISSING'
    print(r['status'],r['kind'],r['detector_seed'],flush=True)
a.out.parent.mkdir(parents=True,exist_ok=True)
with a.out.open('x',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
n=sum(r['status']=='PASS' for r in rows);print(f'ASSETS: {n}/{len(rows)} PASS')
sys.exit(0 if n==len(rows) else 1)
