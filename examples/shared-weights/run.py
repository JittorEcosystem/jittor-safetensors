"""Save and restore a model with tied weights through save_model/load_model."""
import argparse,hashlib
from pathlib import Path

def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _tied_model(torch):
    class TiedLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a=torch.nn.Linear(4,4)
            self.b=self.a
        def forward(self,x):
            return self.b(self.a(x))
    return TiedLinear()

def _fill(torch,model):
    with torch.no_grad():
        model.a.weight.copy_(torch.arange(16,dtype=torch.float32).reshape(4,4))
        model.a.bias.copy_(torch.arange(4,dtype=torch.float32))

def workflow(*,torch=None,device='cpu',workdir=None,output=None,warmup=0,iterations=1,**_):
    """The tutorial's tied Linear model: one buffer, two parameter names."""
    if torch is None:import torch
    from safetensors import safe_open
    from safetensors.torch import load_file,load_model,save_model
    path=Path(output) if output is not None else Path(workdir)/'shared.safetensors'
    path.parent.mkdir(parents=True,exist_ok=True)
    model=_tied_model(torch).to(device);_fill(torch,model)
    save_model(model,str(path))
    saved_keys=sorted(load_file(str(path)))
    with safe_open(str(path),framework='pt',device='cpu') as handle:
        metadata=handle.metadata() or {}
    fresh=_tied_model(torch).to(device)
    missing,unexpected=load_model(fresh,str(path),device=device)
    x=torch.arange(8,dtype=torch.float32).reshape(2,4).to(device)
    reload_exact=(torch.equal(fresh.a.weight,model.a.weight) and torch.equal(fresh.a.bias,model.a.bias))
    forward_equal=torch.equal(fresh(x),model(x))
    storage_shared=(fresh.b is fresh.a and fresh.b.weight is fresh.a.weight
                    and fresh.a.weight.storage().data_ptr()==fresh.b.weight.storage().data_ptr())
    if saved_keys!=['a.bias','a.weight']:raise RuntimeError('save_model kept the wrong alias names: '+repr(saved_keys))
    if metadata!={'b.bias':'a.bias','b.weight':'a.weight'}:raise RuntimeError('dropped-alias metadata differs: '+repr(metadata))
    if missing or unexpected:raise RuntimeError('load_model reported missing/unexpected keys')
    if not (reload_exact and forward_equal and storage_shared):raise RuntimeError('tied weights were not restored')
    return dict(file_sha256=sha256_file(path),file_bytes=path.stat().st_size,saved_keys=saved_keys,
                metadata=metadata,reload_exact=reload_exact,forward_equal=forward_equal,
                storage_shared=storage_shared,placement={'input':device,'output':device},
                assertions=['one name per buffer','alias metadata','exact reload','shared storage','equal forward'],ok=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True,help='new .safetensors file outside this checkout')
    args=parser.parse_args();out=args.output.expanduser().resolve();root=Path(__file__).resolve().parents[2]
    if out==root or root in out.parents:parser.error('choose an output outside the checkout')
    if out.exists():parser.error('output already exists')
    out.parent.mkdir(parents=True,exist_ok=True)
    result=workflow(output=out)
    print(f"Saved tied weights as {result['saved_keys']} and restored the alias")
if __name__=='__main__':main()
