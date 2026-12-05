"""Verify exact distributed file bytes and canonical protocol digests (stdlib only)."""
from pathlib import Path
import json,hashlib,csv,gzip
ROOT=Path(__file__).resolve().parents[1]
def sha(p,compressed=False):
    h=hashlib.sha256()
    with (gzip.open(p,'rb') if compressed else p.open('rb')) as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
m=json.loads((ROOT/'PACKAGE_MANIFEST.json').read_text())
for name,h in m['files_sha256'].items():
    assert sha(ROOT/name)==h,name
n=0
for p in (ROOT/'protocols').glob('*.json'):
    o=json.loads(p.read_text())
    if 'protocol' in o and 'protocol_sha256' in o:
        assert hashlib.sha256(json.dumps(o['protocol'],sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest()==o['protocol_sha256'],p.name
        n+=1
for r in csv.DictReader((ROOT/'provenance/upstream_artifact_inventory.csv').open()):
    if r['status'].startswith('verified'):
        assert sha(ROOT/r['repo_path'],r['status']=='verified_gzip_payload')==r['expected_sha256'],r
print(f'REPOSITORY PASS: {len(m["files_sha256"])} files; {n} canonical protocol digests')
