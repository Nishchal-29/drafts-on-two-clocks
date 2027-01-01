"""Propose/review non-destructive cleanup; apply only after validated T4 integration.
Original layout is preserved byte-for-byte in archive/pre_f12_freeze.zip.
"""
import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from phase_e_tools import read_json,sha256,write_json,require

ROOT=Path(__file__).resolve().parents[1]


def local_dependencies(entries):
    """Conservative AST closure, including optional imports and package initializers."""
    pending=list(entries);found=set()
    def enqueue(name):
        parts=name.split('.')
        for i in range(1,len(parts)+1):
            p=ROOT.joinpath(*parts[:i]);
            for candidate in (p.with_suffix('.py'),p/'__init__.py'):
                if candidate.is_file():pending.append(candidate.relative_to(ROOT).as_posix())
    while pending:
        name=pending.pop()
        if name in found:continue
        p=ROOT/name
        if not p.is_file():raise ValueError(f'Missing dependency entry: {name}')
        found.add(name)
        for node in ast.walk(ast.parse(p.read_text(encoding='utf-8-sig'),filename=name)):
            if isinstance(node,ast.Import):
                for x in node.names:enqueue(x.name)
            elif isinstance(node,ast.ImportFrom):
                if node.level:
                    parts=list(p.relative_to(ROOT).parts[:-1]);base=parts[:len(parts)-node.level+1]
                    mod='.'.join([*base,*((node.module or '').split('.') if node.module else [])])
                else:mod=node.module or ''
                if mod:enqueue(mod)
                for x in node.names:
                    if mod:enqueue(mod+'.'+x.name)
    return found


ENTRYPOINTS=('submission.py','practice.py','metrics.py','tools.py','phase_e_tools.py','benchmark/public_submission.py',
    'benchmark/milestones.py','benchmark/public_milestones.py','benchmark/setup_t4.py','benchmark/prepare_inputs.py','benchmark/consolidate.py')
# Check explicit active tests as well; old research-specific tests run in the snapshot.
# Historical proof tests must run in the exact archived layout; their raw
# source-fingerprint assertions intentionally fail on a refactored tree.
HISTORICAL_POLICY_TESTS=('test_f5r_policy','test_f5s_policy','test_f6_policy','test_f7_policy',
    'test_f9_policy','test_f10_policy','test_f11_policy','test_f12_policy')
TESTS=('test_phase_a','test_phase_b','test_phase_c','test_phase_d','test_phase_d_core','test_phase_e','test_phase_f','test_phase_f_core',
       'test_frozen_f12','test_final_benchmark','test_qwen_canary','test_prefill_graph','test_bucketed_decode_graph','test_grouped_decode_graph',
       'test_exact_verify_graph','test_folded_gqa_graph','test_f12_graph_bank','test_f7_scheduler')



def protected_files():
    return local_dependencies((*ENTRYPOINTS,*(f'tests/{name}.py' for name in TESTS)))


def experiment(name):
    n=name.lower().replace('_','')
    for prefix,label in [('phasef3r','f3r-hybrid-recovery'),('phasef3','f3-hybrid'),('phasef41','f41-separate-packing'),
                         ('phasef42','f42-packed-prefill'),('phasef43','f43-expansion'),('phasef5r','f5-cold-sdpa'),('phasef8','f8-direct-slot'),
                         ('phasef2','f2-fusion'),('phasefmicro','f0-profile'),('phased3','d3-verify')]:
        if n.startswith(prefix):return label
    if n.startswith(('phasef5probe','phasef5tools','phasef5qualify','phasef5requalify')) or n=='phasef5.ipynb':return 'f5-cold-sdpa'
    if n.startswith(('testhybrid','hybrid','testf3r','f3r')):return 'f3r-hybrid-recovery'
    if n.startswith(('testpackedprefill','packedprefill','f42')):return 'f42-packed-prefill'
    if n.startswith(('testf43','f43')):return 'f43-expansion'
    if n.startswith(('testdirectprefill','directprefill','testf8','f8')):return 'f8-direct-slot'
    if n.startswith(('testcoldsdpa','coldsdpa','f5policy')):return 'f5-cold-sdpa'
    return None


def plan():
    manifest=read_json(ROOT/'results/f12_freeze_manifest.json')
    pinned=set(manifest['files'])|protected_files(); snapshot=read_json(ROOT/'archive/pre_f12_freeze_manifest.json')['files']
    eligible=[];blocked=[]
    for name,old_sha in snapshot.items():
        src=ROOT/name; p=Path(name); tag=experiment(p.name); dest=None
        if name in pinned or p.name=='practice.json' or name.startswith('results/final_public_benchmark_'):
            if tag:blocked.append(dict(file=name,reason='active import/evidence dependency'))
            continue
        if p.suffix=='.ipynb':
            if tag:dest=Path('archive/experiments')/tag/'notebooks'/p.name
            elif p.name not in ('final_benchmark.ipynb','colab.ipynb'):dest=Path('notebooks/milestones')/p.name
        elif p.parts[0]=='results' and p.suffix=='.json':
            if tag:dest=Path('archive/experiments')/tag/'results'/p.name
            else:dest=Path('results/qualification')/p.name
        elif tag and p.suffix=='.py':dest=Path('archive/experiments')/tag/'source'/p
        elif p.parts[0]=='tests' and p.stem in HISTORICAL_POLICY_TESTS:dest=Path('archive/historical/tests')/p.name
        elif len(p.parts)==1 and p.suffix=='.py' and p.name.startswith(('phase_f','phase_d','benchmark_phase_a')):
            dest=Path('archive/historical/runners')/p.name
        if dest is None:continue
        if not src.exists():continue
        if sha256(src)!=old_sha:
            blocked.append(dict(file=name,reason='changed since snapshot; review manually'));continue
        eligible.append(dict(source=name,destination=dest.as_posix(),sha256=old_sha))
    return dict(moves=eligible,blocked=blocked,protected_python=sorted(protected_files()),note='Apply only after integrated T4 numerical + official practice validation. No deletion.')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--apply',action='store_true')
    p.add_argument('--qualification',type=Path,default=ROOT/'results/f12_integration_numerical.json')
    p.add_argument('--diagnostics',type=Path,default=ROOT/'results/f12_submission_diagnostics.json')
    p.add_argument('--out',type=Path,default=ROOT/'results/practice.json');a=p.parse_args(argv)
    data=plan();print(f"Eligible moves: {len(data['moves'])}; protected/changed experiment files: {len(data['blocked'])}")
    if not a.apply:
        for row in data['moves']:print(row['source'],'->',row['destination'])
        return
    from benchmark.public_submission import verified_reference,validate_output
    ref,digest=verified_reference();require(a.out.resolve()==(ROOT/'results/practice.json').resolve(),'Validate the official practice.json before cleanup')
    validate_output(a,ref,digest)
    # Preflight every move before changing the tree. Never recursive paths or deletions.
    for row in data['moves']:
        s=(ROOT/row['source']).resolve();d=(ROOT/row['destination']).resolve()
        require(s.is_relative_to(ROOT) and d.is_relative_to(ROOT) and s.is_file() and not d.exists(),'Unsafe/conflicting archive move')
        require(sha256(s)==row['sha256'],'Source changed during cleanup')
    for row in data['moves']:
        s=ROOT/row['source'];d=ROOT/row['destination'];d.parent.mkdir(parents=True,exist_ok=True);s.rename(d)
    verified_reference();write_json(ROOT/'results/f12_cleanup_receipt.json',data)
    print('Cleanup complete; active release manifest still verifies.')

if __name__=='__main__':main()
