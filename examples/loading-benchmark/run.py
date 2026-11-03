"""Benchmark checkpoint loads: official load_file versus torch.load."""
import argparse,gc,hashlib,json,math,resource,statistics,time
from pathlib import Path

def _sha256_file(path):
    digest=hashlib.sha256()
    with open(path,'rb') as handle:
        for block in iter(lambda:handle.read(1<<20),b''):digest.update(block)
    return digest.hexdigest()

def _dtype_name(tensor):
    return str(getattr(tensor,'dtype','unknown')).split('.')[-1]

def _values_digest(torch,tensors):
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

def workflow(*,torch=None,jt=None,model=None,device='cpu',workdir=None,warmup=1,iterations=5,**_):
    """Time mmap reads with load_file against pickle reads with torch.load."""
    if model is None:raise ValueError('loading benchmark needs --model')
    if torch is None:import torch
    from safetensors.torch import load_file
    if device=='cuda': __import__('os').environ.setdefault('SAFETENSORS_FAST_GPU','1')
    path=Path(model).resolve();bin_path=Path(workdir)/'weights.bin'
    def cuda_api():
        module=getattr(torch,'cuda',None)
        return module if module is not None and module.is_available() else None
    def sync():
        if jt is not None:jt.sync_all()
        cuda=cuda_api()
        if device=='cuda' and cuda is not None:cuda.synchronize()
    def release(tensors):
        del tensors;gc.collect()
        if jt is not None:jt.sync_all()
        cuda=cuda_api()
        if device=='cuda' and cuda is not None:cuda.empty_cache()
    reference=load_file(str(path),device='cpu')
    torch.save(reference,str(bin_path))
    tensor_count=len(reference)
    params=sum(math.prod(int(size) for size in tensor.shape) for tensor in reference.values())
    dtypes=sorted({_dtype_name(tensor) for tensor in reference.values()})
    del reference;gc.collect()
    safetensors_probe=load_file(str(path),device='cpu')
    safetensors_digest=_values_digest(torch,safetensors_probe)
    del safetensors_probe;gc.collect()
    pytorch_probe=torch.load(str(bin_path),map_location='cpu')
    pytorch_digest=_values_digest(torch,pytorch_probe)
    del pytorch_probe;gc.collect()
    if safetensors_digest!=pytorch_digest:raise RuntimeError('pickle and safetensors weights differ')
    def measure(loader):
        times=[]
        for _ in range(warmup+iterations):
            sync();start=time.perf_counter();tensors=loader();sync()
            times.append(time.perf_counter()-start)
            if len(tensors)!=tensor_count:raise RuntimeError('loaded tensor count differs')
            for tensor in tensors.values():
                if tensor.device.type!=device:raise RuntimeError('loaded tensor is not on the requested device')
            release(tensors)
        return times[warmup:],times
    safetensors_times,all_safetensors=measure(lambda:load_file(str(path),device=device))
    pytorch_times,all_pytorch=measure(lambda:torch.load(str(bin_path),map_location=device))
    safetensors_median=statistics.median(safetensors_times);pytorch_median=statistics.median(pytorch_times)
    peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    peak_allocated=None
    if device=='cuda':
        try:peak_allocated=int(torch.cuda.max_memory_allocated(0))
        except Exception:peak_allocated=None
    return dict(model_sha256=_sha256_file(path),model_bytes=path.stat().st_size,
                tensor_count=tensor_count,params=params,dtype=dtypes[0] if len(dtypes)==1 else '+'.join(dtypes),
                warmup=warmup,iterations=iterations,
                safetensors_seconds=safetensors_times,pytorch_seconds=pytorch_times,
                safetensors_all_seconds=all_safetensors,pytorch_all_seconds=all_pytorch,
                safetensors_median=safetensors_median,pytorch_median=pytorch_median,
                speedup=pytorch_median/safetensors_median,values_sha256=safetensors_digest,
                tensors_verified=tensor_count,peak_rss_bytes=peak_rss,
                peak_cuda_allocated_bytes=peak_allocated,
                placement={'input':device,'output':device},
                assertions=['tensor count','device placement','equal values','pickle load'],ok=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True,help='safetensors checkpoint')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--workdir',type=Path,required=True,help='scratch directory outside this checkout')
    parser.add_argument('--warmup',type=int,default=1)
    parser.add_argument('--iterations',type=int,default=5)
    args=parser.parse_args();root=Path(__file__).resolve().parents[2]
    workdir=args.workdir.expanduser().resolve()
    if workdir==root or root in workdir.parents:parser.error('choose a workdir outside the checkout')
    workdir.mkdir(parents=True,exist_ok=True)
    result=workflow(model=args.model,device=args.device,workdir=workdir,
                    warmup=args.warmup,iterations=args.iterations)
    print(f"load_file {result['safetensors_median']:.6g} s vs torch.load "
          f"{result['pytorch_median']:.6g} s ({result['speedup']:.2f}x)")
if __name__=='__main__':
    main()
