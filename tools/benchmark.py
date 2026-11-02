"""Measure deterministic Safetensors save/load round trips in a separate environment."""
import argparse,hashlib,json,time,statistics
from _runtime import outside_output,runtime_context,sync

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--backend',required=True,choices=['jittor','torch']);p.add_argument('--device',choices=['cpu'],default='cpu');p.add_argument('--elements',type=int,default=1048576);p.add_argument('--iterations',type=int,default=10);p.add_argument('--warmup',type=int,default=2);p.add_argument('--evidence',required=True);a=p.parse_args()
    if min(a.elements,a.iterations)<1 or a.warmup<0:p.error('positive shape/iterations and nonnegative warmup required')
    output=outside_output(a.evidence);record=dict(kind='roundtrip',backend=a.backend,device=a.device,shape=[a.elements],dtype='float32',seed=0,warmup=a.warmup,iterations=a.iterations);code=1
    try:
        with runtime_context(a.backend,a.device) as (torch,jt,identity):
            record.update(identity)
            from safetensors.torch import save,load
            x=torch.arange(a.elements,dtype=torch.float32,device='cpu');sync(torch,jt)
            times=[];payload=None
            for i in range(a.warmup+a.iterations):
                sync(torch,jt);start=time.perf_counter();payload=save({'weight':x});y=load(payload)['weight'];sync(torch,jt);elapsed=time.perf_counter()-start
                if y.device.type!='cpu' or y.dtype!=x.dtype or tuple(y.shape)!=tuple(x.shape) or not torch.equal(x,y):raise RuntimeError('roundtrip value/shape/dtype/device differs')
                if i>=a.warmup:times.append(elapsed)
            record.update(payload_sha256=hashlib.sha256(payload).hexdigest(),payload_bytes=len(payload),median_seconds=statistics.median(times),seconds=times,placement={'input':'cpu','output':'cpu'},assertions=['exact values','shape','dtype','device'])
        record.update(identity);code=0
    except Exception as error:record['error']=type(error).__name__+': '+str(error)
    record['exit_code']=code
    with output.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
    print(json.dumps(record,indent=2));return code
if __name__=='__main__':raise SystemExit(main())
