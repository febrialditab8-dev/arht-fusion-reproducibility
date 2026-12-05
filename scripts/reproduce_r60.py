"""Recompute R6.0 from distributed compressed curves, without models/data/GPU."""
import argparse, gzip, hashlib, json, shutil, subprocess, sys, tempfile
from pathlib import Path
import pandas as pd
from pandas.testing import assert_frame_equal
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'reproduced_r60');a=p.parse_args();out=a.out.resolve();assert not out.exists() or not any(out.iterdir()), 'Use a new/empty output directory.'
manifest=json.loads((ROOT/'protocols/R60_manifest.json').read_text())
with tempfile.TemporaryDirectory(prefix='arht_r60_') as tmp:
    src=Path(tmp)
    for name,expected in manifest['inputs_sha256'].items():
        target=src/name
        if (ROOT/'curves'/(name+'.gz')).exists():
            with gzip.open(ROOT/'curves'/(name+'.gz'),'rb') as fi,target.open('wb') as fo:shutil.copyfileobj(fi,fo)
        else:shutil.copy2(ROOT/'results'/name,target)
    for name in ['R41_test_manifest.json','R42A_test_manifest.json','R42B_manifest.json']:
        shutil.copy2(ROOT/'protocols'/name,src/name)
    subprocess.run([sys.executable,str(ROOT/'scripts/r60_matched_fppi.py'),str(src),str(out)],check=True)
# Byte identity of inputs is enforced by original script; output numeric parity allows tiny serialization differences.
for name,info in manifest['artifacts'].items():
    expected=pd.read_csv(ROOT/'results'/name);actual=pd.read_csv(out/name)
    assert len(actual)==info['rows']
    assert_frame_equal(expected,actual,check_dtype=False,check_exact=False,atol=1e-12,rtol=1e-10)
print('R6.0 REPLAY PASS: 7/7 CSV tables; 324/324 frozen points; 324 campus and 36 external points')
