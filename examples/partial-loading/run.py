"""Read tensor slices on demand through the official safe_open API."""
import argparse,hashlib
from pathlib import Path

def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def sha256_tensor(tensor):
    import numpy as np
    array=np.ascontiguousarray(tensor.detach().cpu().float().numpy())
    return hashlib.sha256(array.tobytes()).hexdigest()

def workflow(*,torch=None,device='cpu',workdir=None,output=None,warmup=0,iterations=1,**_):
    """Save two tensors, then read one whole and one half-width slice lazily."""
    if torch is None:import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    path=Path(output) if output is not None else Path(workdir)/'partial.safetensors'
    path.parent.mkdir(parents=True,exist_ok=True)
    tensors={'attention':torch.arange(6,dtype=torch.float32).reshape(2,3),
             'embedding':torch.arange(24,dtype=torch.float32).reshape(6,4)}
    save_file(tensors,str(path))
    with safe_open(str(path),framework='pt',device=device) as handle:
        keys=sorted(handle.keys())
        handle_slice=handle.get_slice('embedding')
        full_shape=handle_slice.get_shape()
        part=handle_slice[:,:2]
        whole=handle.get_tensor('attention')
    if keys!=sorted(tensors):raise RuntimeError('slice reader key set differs')
    if tuple(full_shape)!=(6,4):raise RuntimeError('slice shape differs')
    if tuple(part.shape)!=(6,2) or part.device.type!=device:raise RuntimeError('slice read is not a 6x2 tensor on the requested device')
    if tuple(whole.shape)!=(2,3) or whole.device.type!=device:raise RuntimeError('whole-tensor read differs')
    expected_part=tensors['embedding'][:,:2]
    if not torch.equal(part.to('cpu'),expected_part):raise RuntimeError('slice values differ')
    if not torch.equal(whole.to('cpu'),tensors['attention']):raise RuntimeError('whole-tensor values differ')
    return dict(file_sha256=sha256_file(path),file_bytes=path.stat().st_size,keys=keys,
                slice_name='embedding',slice_shape=list(part.shape),full_shape=list(full_shape),
                slice_sha256=sha256_tensor(part),tensor_sha256=sha256_tensor(whole),
                placement={'input':device,'output':device},
                assertions=['lazy slice values','slice shape','whole tensor values','device'],exact=True,ok=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True,help='new .safetensors file outside this checkout')
    args=parser.parse_args();out=args.output.expanduser().resolve();root=Path(__file__).resolve().parents[2]
    if out==root or root in out.parents:parser.error('choose an output outside the checkout')
    if out.exists():parser.error('output already exists')
    out.parent.mkdir(parents=True,exist_ok=True)
    result=workflow(output=out)
    print(f"Read {result['slice_name']} slice {result['slice_shape']} from {out}")
if __name__=='__main__':main()
