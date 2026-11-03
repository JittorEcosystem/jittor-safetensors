"""Save and load an ordinary state dictionary through the official API."""
import argparse,hashlib,statistics,time
from pathlib import Path

def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def workflow(*,torch=None,jt=None,device='cpu',workdir=None,output=None,warmup=0,iterations=1,**_):
    """Save a 3x4 weight with save_file and verify load_file exactly."""
    if torch is None:import torch
    from safetensors.torch import save_file,load_file
    path=Path(output) if output is not None else Path(workdir)/'example.safetensors'
    path.parent.mkdir(parents=True,exist_ok=True)
    tensors={'weight':torch.arange(12,dtype=torch.float32,device='cpu').reshape(3,4)}
    times=[]
    for _ in range(warmup+iterations):
        start=time.perf_counter()
        save_file(tensors,str(path))
        restored=load_file(str(path),device=device)
        times.append(time.perf_counter()-start)
        if restored.keys()!=tensors.keys():raise RuntimeError('key set changed across roundtrip')
        if restored['weight'].device.type!=device:raise RuntimeError('reloaded tensor moved off the requested device')
        if tuple(restored['weight'].shape)!=(3,4) or not torch.equal(restored['weight'].to('cpu'),tensors['weight']):raise RuntimeError('reloaded values differ')
    return dict(shape=[12],dtype='float32',seed=0,warmup=warmup,iterations=iterations,
                payload_sha256=sha256_file(path),payload_bytes=path.stat().st_size,
                median_seconds=statistics.median(times),seconds=times,
                placement={'input':'cpu','output':device},
                assertions=['exact values','shape','dtype','device'],exact=True,ok=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True,help='new .safetensors file outside this checkout')
    args=parser.parse_args();out=args.output.expanduser().resolve();root=Path(__file__).resolve().parents[2]
    if out==root or root in out.parents:parser.error('choose an output outside the checkout')
    if out.exists():parser.error('output already exists')
    out.parent.mkdir(parents=True,exist_ok=True)
    workflow(output=out)
    print(f'Saved and verified {out}')
if __name__=='__main__':main()
