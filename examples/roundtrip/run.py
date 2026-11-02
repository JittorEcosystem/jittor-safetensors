"""Save and load an ordinary state dictionary through the official API."""
import argparse
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True,help='new .safetensors file outside this checkout')
    args=parser.parse_args();out=args.output.expanduser().resolve();root=Path(__file__).resolve().parents[2]
    if out==root or root in out.parents:parser.error('choose an output outside the checkout')
    if out.exists():parser.error('output already exists')
    out.parent.mkdir(parents=True,exist_ok=True)
    import torch
    from safetensors.torch import save_file,load_file
    tensors={'weight':torch.arange(12,dtype=torch.float32,device='cpu').reshape(3,4)}
    save_file(tensors,str(out));restored=load_file(str(out),device='cpu')
    assert restored.keys()==tensors.keys()
    assert torch.equal(restored['weight'],tensors['weight'])
    print(f'Saved and verified {out}')
if __name__=='__main__':main()
