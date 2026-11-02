"""Verify complete installed core/frontend payloads against source-built recipe files."""
import hashlib,json
from importlib import metadata
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def payload(root,exclude_compat=False):
    files={}
    for p in sorted(root.rglob('*')):
        relative=p.relative_to(root)
        if exclude_compat and relative.parts[0]=='compat':continue
        if '__pycache__' in relative.parts:continue
        if p.is_symlink():raise RuntimeError('symlink in framework runtime')
        if p.is_file():files[relative.as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    return files

def digest(files):return hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def verify(commits):
    lock=json.loads((ROOT/'support/framework-runtime.json').read_text());result={}
    for name,commit in commits.items():
        expected=lock[name]
        if expected['commit']!=commit:raise RuntimeError('framework payload lock source differs')
        dist=metadata.distribution(name)
        root=Path(dist.locate_file('jittor/compat' if name=='jittor-compat' else 'jittor')).resolve()
        actual=payload(root,exclude_compat=name=='jittor')
        if actual!=expected['files']:raise RuntimeError('framework runtime added, missing or changed file: '+name)
        result[name]=digest(actual)
    return result

def expected_digests():
    lock=json.loads((ROOT/'support/framework-runtime.json').read_text())
    return {name:digest(row['files']) for name,row in lock.items()}
