"""Reproduce the exact 17-variant benchmark from the immutable original snapshot.
The archived source fingerprints intentionally do not match the release tree.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]
SNAPSHOT=ROOT/'archive/pre_f12_freeze.zip'
MANIFEST=ROOT/'archive/pre_f12_freeze_manifest.json'


def extract_verified(destination):
    m=json.loads(MANIFEST.read_text(encoding='utf-8'))
    require=lambda b,msg: None if b else (_ for _ in ()).throw(ValueError(msg))
    require(hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest()==m['sha256'],'Snapshot digest mismatch')
    destination=Path(destination).resolve()
    with zipfile.ZipFile(SNAPSHOT) as z:
        require(set(z.namelist())==set(m['files'])|{'snapshot_sha256.json'},'Snapshot inventory mismatch')
        for name,digest in m['files'].items():
            path=(destination/name).resolve()
            require(path.is_relative_to(destination),'Unsafe snapshot path')
            content=z.read(name); require(hashlib.sha256(content).hexdigest()==digest,'Changed snapshot member: '+name)
            path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(content)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify-only',action='store_true');p.add_argument('--out',type=Path)
    p.add_argument('--schedule',choices=('blocks','rounds'),default='blocks');p.add_argument('--cooldown-s',type=float,default=1.5)
    p.add_argument('--no-bridges',action='store_true')
    a=p.parse_args(argv)
    if not a.verify_only and not a.out:p.error('--out required for replay')
    out=a.out.resolve() if a.out else None
    with tempfile.TemporaryDirectory(prefix='f12_original_') as d:
        extract_verified(d)
        if a.verify_only:
            argv=[sys.executable,'-u','-c','from phase_final_benchmark import verified_manifest; m=verified_manifest(); print("Historical proof verified:",m["f12_previous_gate"])']
        else:
            argv=[sys.executable,'-u','phase_final_benchmark.py','--out',str(out),'--schedule',a.schedule,'--cooldown-s',str(a.cooldown_s)]
            if a.no_bridges:argv.append('--no-bridges')
        subprocess.run(argv,cwd=d,check=True)

if __name__=='__main__':main()
