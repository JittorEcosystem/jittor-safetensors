"""Rebuild installed runtime locks after comparing every byte with fixed Git objects."""
import argparse,json,subprocess
from importlib import metadata
from pathlib import Path
from framework_identity import ROOT,payload

def git_blobs(repository,queries):
    process=subprocess.run(['git','-C',str(repository),'cat-file','--batch'],input=('\n'.join(queries)+'\n').encode(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
    data=process.stdout;position=0;blobs={}
    for query in queries:
        end=data.index(b'\n',position);header=data[position:end].split();position=end+1
        if header[-1]==b'missing':continue
        if len(header)!=3 or header[1]!=b'blob':raise ValueError('expected a Git source blob: '+query)
        size=int(header[2]);blobs[query]=data[position:position+size];position+=size+1
    return blobs

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source-repository',type=Path,required=True,help='local Jittor Git repository containing both pinned commits');parser.add_argument('--write',action='store_true');args=parser.parse_args()
    config=json.loads((ROOT/'compatibility.json').read_text());framework=config.get('framework',config.get('framework_source'))
    commits={'jittor':framework['commit'],'jittor-compat':framework.get('compat_commit',framework['commit'])};result={}
    for name,commit in commits.items():
        if metadata.version(name)!=framework['version']:raise ValueError('installed framework version differs')
        root=Path(metadata.distribution(name).locate_file('jittor/compat' if name=='jittor-compat' else 'jittor')).resolve();files=payload(root,name=='jittor')
        paths={n:([commit+':compat/'+n] if name=='jittor-compat' else [commit+':python/jittor/'+n,commit+':'+n]) for n in files}
        blobs=git_blobs(args.source_repository,[q for candidates in paths.values() for q in candidates])
        for n,candidates in paths.items():
            actual=(root/n).read_bytes()
            if not any(q in blobs and blobs[q]==actual for q in candidates):raise ValueError('installed file does not match pinned Git source: '+name+'/'+n)
        result[name]={'commit':commit,'files':files}
    path=ROOT/'support/framework-runtime.json'
    if args.write:path.write_text(json.dumps(result,indent=2)+'\n')
    elif json.loads(path.read_text())!=result:raise ValueError('framework payload lock is stale')
    print('Verified all installed framework bytes against pinned Git source objects')
if __name__=='__main__':main()
