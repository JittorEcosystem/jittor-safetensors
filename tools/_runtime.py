"""Fail-closed installed package identity and CPU/CUDA execution context."""
from contextlib import contextmanager, ExitStack
from importlib import metadata
import hashlib,json,os,platform,sys
from pathlib import Path
from upstream_inventory import ROOT,inventory,check
import framework_identity

def cpu_name():
    path=Path('/proc/cpuinfo')
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith('model name'):return line.split(':',1)[1].strip()
    return platform.processor() or platform.machine()

def outside_output(value):
    p=Path(value).expanduser().resolve()
    if p==ROOT or ROOT in p.parents:raise ValueError('raw evidence must be outside checkout')
    if p.exists():raise FileExistsError(p)
    p.parent.mkdir(parents=True,exist_ok=True);return p

def validate_owner(torch,backend,jt=None):
    candidate=jt is not None and issubclass(torch.Tensor,jt.Var)
    if candidate!=(backend=='jittor'):raise RuntimeError('tensor owner differs from requested backend')
    if backend=='torch' and not hasattr(torch,'_C'):raise RuntimeError('native torch extension missing')

def installed_upstream(lock):
    import safetensors
    if metadata.version('safetensors')!=lock['version']:raise RuntimeError('upstream version mismatch')
    root=Path(safetensors.__file__).resolve().parent
    if ROOT in root.parents:raise RuntimeError('snapshot shadows installed upstream')
    got=inventory(root)
    if got!=lock['wheel']['files']:raise RuntimeError('installed Safetensors payload differs from official wheel; added/missing/changed file or unadmitted platform')
    return got

def sync(torch,jt):
    if jt is not None:jt.sync_all()

@contextmanager
def runtime_context(backend,device='cpu',candidate_overlay=None):
    if device not in ('cpu','cuda'):raise ValueError('This execution recipe admits CPU and CUDA only')
    overlay=None
    if candidate_overlay:
        # Job-scoped source overlay: the caller copied the pinned package and
        # applied a candidate compat patch. The pinned payload identity is
        # intentionally not claimed; the overlay path and file hash are recorded.
        overlay=Path(candidate_overlay).expanduser().resolve()
        if not (overlay/'jittor/__init__.py').is_file():raise ValueError('candidate overlay lacks jittor/__init__.py')
        sys.path.insert(0,str(overlay))
    lock,_=check();config=json.loads((ROOT/'compatibility.json').read_text())
    if backend=='jittor':os.environ['JITTOR_TORCH_SHIM']='1'
    elif os.environ.get('JITTOR_TORCH_SHIM')=='1':raise RuntimeError('native reference inherits shim')
    import torch
    jt=None
    if device=='cuda' and backend=='torch' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but native torch sees no device')
    if backend=='jittor':
        import jittor as jt
        for name in (('jittor','jittor-compat') if overlay is None else ()):
            dist=metadata.distribution(name);direct=json.loads(dist.read_text('direct_url.json') or '{}')
            wanted=config['framework'].get('compat_commit',config['framework']['commit']) if name=='jittor-compat' else config['framework']['commit']
            if dist.version!=config['framework']['version'] or wanted not in direct.get('url','') and direct.get('vcs_info',{}).get('commit_id')!=wanted:raise RuntimeError('framework source/version differs from recipe')
    framework_commits={'jittor':config['framework']['commit'],'jittor-compat':config['framework'].get('compat_commit',config['framework']['commit'])}
    framework_before=framework_identity.verify(framework_commits) if jt and overlay is None else None
    validate_owner(torch,backend,jt or sys.modules.get('jittor'))
    with ExitStack() as stack:
        before=None
        if jt is not None:
            stack.enter_context(jt.runtime.scope(use_cuda=int(device=='cuda'),backend_fallback='error'));before=int(jt.core.backend_fallback_count())
        probe=torch.ones(4,device=device)
        if probe.device.type!=device or (probe+probe).sum().item()!=8:raise RuntimeError(device+' device probe failed')
        sync(torch,jt)
        candidate=None
        if jt is not None and overlay is not None:
            codec=Path(jt.__file__).resolve().parent/'compat/torch/serialization/safetensors.py'
            candidate=dict(overlay=str(overlay),jittor_file=str(Path(jt.__file__).resolve()),compat_file=str(codec),compat_sha256=hashlib.sha256(codec.read_bytes()).hexdigest(),base_commit=config['framework']['commit'])
        identity=dict(backend=backend,device=device,hardware=cpu_name(),tensor_owner=torch.Tensor.__module__,versions={'safetensors':metadata.version('safetensors'),'torch':str(torch.__version__)},upstream_commit=lock['commit'],upstream_files_sha256=installed_upstream(lock),framework_commit=None if candidate else (config['framework']['commit'] if jt else None),compat_commit=None if candidate else (config['framework'].get('compat_commit',config['framework']['commit']) if jt else None),fallback_before=before,framework_payload_sha256=framework_before,candidate_overlay=candidate)
        if device=='cuda':
            try:identity['device_name']=torch.cuda.get_device_name(0)
            except Exception:identity['device_name']=None
        for dependency in ('numpy','pytest','jittor','jittor-compat'):
            if dependency.startswith('jittor') and jt is None:continue
            try:identity['versions'][dependency]=metadata.version(dependency)
            except metadata.PackageNotFoundError:
                if dependency.startswith('jittor'):raise
        try:yield torch,jt,identity
        finally:
            sync(torch,jt)
            if jt and overlay is None and framework_identity.verify(framework_commits)!=framework_before:raise RuntimeError('framework changed during execution')
            if installed_upstream(lock)!=identity['upstream_files_sha256']:raise RuntimeError('upstream changed during execution')
            identity['fallback_after']=int(jt.core.backend_fallback_count()) if jt else None
            if jt and identity['fallback_after']!=before:raise RuntimeError('backend fallback occurred')
