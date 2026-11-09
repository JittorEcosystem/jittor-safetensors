"""Verify the complete byte-preserved source selection and regenerate its catalog."""
import argparse, ast, hashlib, json, platform
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def wheels(lock):
    """Every admitted official wheel; the first entry remains the canonical CPU one."""
    return [lock['wheel'], *lock.get('additional_wheels', [])]

def platform_wheel(lock):
    """Select the admitted wheel for this machine and fail closed for others."""
    machine=platform.machine().lower()
    tag='x86_64' if machine in ('x86_64','amd64') else 'aarch64' if machine in ('aarch64','arm64') else machine
    for wheel in wheels(lock):
        if tag in wheel['platform'].split():return wheel
    raise ValueError('unadmitted platform: '+machine)
def inventory(root):
    result={}
    for p in sorted(root.rglob('*')):
        if p.is_symlink(): raise ValueError('symlink in source inventory')
        if p.is_file() and '__pycache__' not in p.parts:
            result[p.relative_to(root).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    return result

def discover(root, lock):
    rows=[]
    for name in lock['files']:
        if name.startswith('bindings/python/tests/test_') and name.endswith('.py'):
            tree=ast.parse((root/name).read_text())
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    for method in node.body:
                        if isinstance(method,ast.FunctionDef) and method.name.startswith('test_'):
                            rows.append(dict(kind='test',node=name.removeprefix('bindings/python/')+'::'+node.name+'::'+method.name,source=name))
                elif isinstance(node,ast.FunctionDef) and node.name.startswith('test_'):
                    rows.append(dict(kind='test',node=name.removeprefix('bindings/python/')+'::'+node.name,source=name))
        elif name.startswith('docs/source/') and name.endswith(('.md','.mdx')):
            rows.append(dict(kind='guide',source=name))
    return rows

def check(update=False):
    lock=json.loads((ROOT/'upstream/lock.json').read_text()); snapshot=ROOT/'upstream/snapshot'
    if inventory(snapshot)!=lock['files']: raise ValueError('upstream inventory changed, added or missing files')
    for name,digest in lock['files'].items():
        prefix='bindings/python/py_src/safetensors/'
        if name.startswith(prefix) and lock['wheel']['files'].get(name.removeprefix(prefix))!=digest:raise ValueError('official wheel differs from original runtime source')
    catalog=discover(snapshot,lock); path=ROOT/'upstream/catalog.json'
    if update:path.write_text(json.dumps(catalog,indent=2)+'\n')
    elif json.loads(path.read_text())!=catalog:raise ValueError('stale upstream catalog')
    return lock,catalog
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--update',action='store_true');a=p.parse_args();l,c=check(a.update);print(f'Verified {len(l["files"])} files, {len(c)} discovery entries')
