"""Parse checkpoint metadata with HTTP range requests instead of downloading it."""
import argparse,hashlib,http.server,json,os,struct,threading
from collections import Counter
from pathlib import Path

class _RangeHandler(http.server.BaseHTTPRequestHandler):
    """Serve one file, honouring a single ``Range: bytes=a-b`` request."""
    file_path=None
    def log_message(self,*args):
        pass
    def do_GET(self):
        size=os.path.getsize(self.file_path)
        header=self.headers.get('Range')
        start,end=0,size-1;status=200
        if header and header.startswith('bytes='):
            first,last=header[len('bytes='):].split('-',1)
            if first=='':start=max(0,size-int(last))
            else:
                start=int(first);end=int(last) if last else size-1
            end=min(end,size-1)
            if start>end or start>=size:
                self.send_response(416);self.send_header('Content-Range',f'bytes */{size}');self.end_headers();return
            status=206
        with open(self.file_path,'rb') as handle:
            handle.seek(start);payload=handle.read(end-start+1)
        self.send_response(status)
        self.send_header('Accept-Ranges','bytes')
        self.send_header('Content-Length',str(len(payload)))
        self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
        self.end_headers();self.wfile.write(payload)

def _sha256_file(path):
    digest=hashlib.sha256()
    with open(path,'rb') as handle:
        for block in iter(lambda:handle.read(1<<20),b''):digest.update(block)
    return digest.hexdigest()

def _fetch(url,start,end):
    import urllib.request
    request=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
    with urllib.request.urlopen(request,timeout=30) as response:
        if response.status!=206:raise RuntimeError('range request was not honoured: '+str(response.status))
        return response.read()

def _params(header):
    import math
    return sum(math.prod(entry['shape']) for name,entry in header.items() if name!='__metadata__')

def workflow(*,model=None,device='cpu',workdir=None,warmup=0,iterations=1,**_):
    """Fetch the 8-byte length and JSON header over range requests, then compare."""
    if model is None:raise ValueError('metadata workflow needs --model')
    if device!='cpu':raise ValueError('metadata parsing is host-side; select the cpu device')
    path=Path(model).resolve();size=path.stat().st_size
    server=http.server.ThreadingHTTPServer(('127.0.0.1',0),_RangeHandler)
    _RangeHandler.file_path=str(path)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    url=f'http://127.0.0.1:{server.server_address[1]}/model.safetensors'
    fetched=0
    try:
        length_bytes=_fetch(url,0,7);fetched+=len(length_bytes)
        header_length=struct.unpack('<Q',length_bytes)[0]
        header_bytes=_fetch(url,8,7+header_length);fetched+=len(header_bytes)
        header=json.loads(header_bytes)
    finally:
        server.shutdown();server.server_close();thread.join(timeout=5)
    for name,entry in header.items():
        if name=='__metadata__':continue
        start,end=entry['data_offsets']
        if not (0<=start<=end<=size-8-header_length):raise RuntimeError('tensor offsets leave the file: '+name)
    with open(path,'rb') as handle:
        local_length=struct.unpack('<Q',handle.read(8))[0]
        local_header=json.loads(handle.read(local_length))
    if local_header!=header or local_length!=header_length:raise RuntimeError('range-parsed header differs from the local file')
    canonical=json.dumps(header,sort_keys=True,separators=(',',':')).encode()
    dtypes=Counter(entry['dtype'] for name,entry in header.items() if name!='__metadata__')
    metadata=header.get('__metadata__')
    tensor_count=sum(dtypes.values())
    return dict(model_sha256=_sha256_file(path),model_bytes=size,
                header_sha256=hashlib.sha256(canonical).hexdigest(),header_bytes=header_length,
                tensor_count=tensor_count,dtype_counts=dict(sorted(dtypes.items())),params=_params(header),
                metadata=metadata,requests=2,fetched_bytes=fetched,local_matches=True,
                placement={'input':'cpu','output':'cpu'},
                assertions=['range header parse','offset bounds','local header equality'],ok=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True,help='safetensors checkpoint')
    args=parser.parse_args()
    result=workflow(model=args.model)
    print(f"Parsed {result['tensor_count']} tensors from {result['header_bytes']} header bytes")
if __name__=='__main__':
    main()
