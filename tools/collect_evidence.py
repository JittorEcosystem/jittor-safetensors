"""Merge raw execution evidence into support/results.json after fail-closed validation."""
import argparse,json
from pathlib import Path
from upstream_inventory import ROOT,check
from support_matrix import TASKS,validate

KIND_ORDER=[kind for _,kind in TASKS]
DEVICE_ORDER={'cpu':0,'cuda':1,'rocm':2,'ascend':3}

def key(run):return (run['kind'],run['backend'],run['device'])
def order(run):
    return (KIND_ORDER.index(run['kind']) if run['kind'] in KIND_ORDER else len(KIND_ORDER),
            0 if run['backend']=='jittor' else 1,DEVICE_ORDER.get(run['device'],9))

def merge(runs,incoming):
    """A selected configuration is one (kind, backend, device) row; new runs replace it."""
    replaced={key(run) for run in incoming}
    merged=[run for run in runs if key(run) not in replaced]+incoming
    merged.sort(key=order)
    return merged

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence',nargs='+',type=Path,help='raw JSON records written by the execution tools')
    parser.add_argument('--results',type=Path,default=ROOT/'support/results.json')
    parser.add_argument('--host-passed',type=int,help='actual passing count from the host-test run that produced the edits')
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    lock,_=check();results=json.loads(args.results.read_text())
    incoming=[]
    for path in args.evidence:
        record=json.loads(path.read_text());validate(record,lock);incoming.append(record)
    results['runs']=merge(results['runs'],incoming)
    if args.host_passed is not None:results.setdefault('host',{})['passed']=args.host_passed
    text=json.dumps(results,indent=2,ensure_ascii=False)+'\n'
    if args.write:args.results.write_text(text)
    elif args.results.read_text()!=text:raise ValueError('results ledger is stale; rerun with --write')
    print(f'Merged {len(incoming)} evidence records; {len(results["runs"])} runs recorded')
if __name__=='__main__':main()
