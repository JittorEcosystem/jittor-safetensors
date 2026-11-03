"""Convert pickled PyTorch weights to safetensors and verify every value."""
import argparse,gc,hashlib,json,math
from pathlib import Path

def _sha256_file(path):
    digest=hashlib.sha256()
    with open(path,'rb') as handle:
        for block in iter(lambda:handle.read(1<<20),b''):digest.update(block)
    return digest.hexdigest()

def _dtype_name(tensor):
    return str(getattr(tensor,'dtype','unknown')).split('.')[-1]

def _values_digest(torch,tensors):
    """Backend-independent digest over names, dtypes, shapes and values."""
    digest=hashlib.sha256()
    for name in sorted(tensors):
        tensor=tensors[name]
        digest.update(name.encode());digest.update(b'\0')
        digest.update(_dtype_name(tensor).encode());digest.update(b'\0')
        digest.update(json.dumps([int(size) for size in tensor.shape]).encode());digest.update(b'\0')
        array=tensor.detach().to('cpu')
        if _dtype_name(tensor) in ('float16','float32','float64','bfloat16'):array=array.float()
        digest.update(array.contiguous().numpy().tobytes())
    return digest.hexdigest()

def workflow(*,torch=None,model=None,device='cpu',workdir=None,output=None,warmup=0,iterations=1,**_):
    """pickle .bin -> load -> official save_file -> reload and compare."""
    if model is None:raise ValueError('conversion workflow needs --model')
    if torch is None:import torch
    from safetensors.torch import load_file,save_file
    source_path=Path(model).resolve()
    bin_path=Path(output) if output is not None else Path(workdir)/'weights.bin'
    output_path=Path(workdir)/'weights.safetensors'
    bin_path.parent.mkdir(parents=True,exist_ok=True)
    source=load_file(str(source_path),device='cpu')
    source_digest=_values_digest(torch,source)
    params=sum(math.prod(int(size) for size in tensor.shape) for tensor in source.values())
    tensor_count=len(source);keys=sorted(source)
    torch.save(source,str(bin_path))
    del source;gc.collect()
    restored=torch.load(str(bin_path),map_location='cpu')
    if sorted(restored)!=keys:raise RuntimeError('pickled key set differs')
    save_file(restored,str(output_path))
    converted_digest=_values_digest(torch,restored)
    del restored;gc.collect()
    reread=load_file(str(output_path),device='cpu')
    reread_digest=_values_digest(torch,reread)
    del reread;gc.collect()
    exact=(source_digest==converted_digest==reread_digest)
    if not exact:raise RuntimeError('converted weights differ from the source checkpoint')
    return dict(model_sha256=_sha256_file(source_path),model_bytes=source_path.stat().st_size,
                tensor_count=tensor_count,params=params,values_sha256=source_digest,
                converted_values_sha256=converted_digest,bin_bytes=bin_path.stat().st_size,
                output_bytes=output_path.stat().st_size,exact=exact,
                placement={'input':'cpu','output':'cpu'},
                assertions=['key set','every value','converted file reload'],ok=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True,help='source safetensors checkpoint')
    parser.add_argument('--output',type=Path,required=True,help='new .bin file outside this checkout')
    args=parser.parse_args();root=Path(__file__).resolve().parents[2]
    out=args.output.expanduser().resolve()
    if out==root or root in out.parents:parser.error('choose an output outside the checkout')
    if out.exists():parser.error('output already exists')
    out.parent.mkdir(parents=True,exist_ok=True)
    result=workflow(model=args.model,workdir=out.parent,output=out)
    print(f"Converted {result['tensor_count']} tensors ({result['params']} parameters) exactly")
if __name__=='__main__':
    main()
