"""Run original official CPU nodes from an isolated tests-only working tree."""
import argparse,json,os,shutil,sys,tempfile
from pathlib import Path
from _runtime import outside_output,runtime_context
from upstream_inventory import ROOT,check
class Evidence:
    def __init__(self):self.reports=[];self.collected=[];self.collection_errors=[]
    def pytest_collection_finish(self,session):self.collected=[i.nodeid for i in session.items]
    def pytest_collectreport(self,report):
        if report.failed:self.collection_errors.append(str(report.longrepr))
    def pytest_runtest_logreport(self,report):
        self.reports.append(dict(nodeid=report.nodeid,when=report.when,outcome=report.outcome,wasxfail=getattr(report,'wasxfail',None),detail=str(report.longrepr) if report.longrepr else None))
def passed_nodes(reports):
    groups={}
    for r in reports:groups.setdefault(r['nodeid'],[]).append(r)
    return sorted(n for n,rs in groups.items() if len(rs)==3 and {r['when'] for r in rs}=={'setup','call','teardown'} and all(r['outcome']=='passed' and not r.get('wasxfail') for r in rs))
def select(lock,nodes):
    for node in nodes:
        if 'bindings/python/'+node.split('::')[0] not in lock['files'] or not node.startswith('tests/'):raise ValueError('unlocked official test')
    return nodes

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--backend',required=True,choices=['jittor','torch']);p.add_argument('--device',choices=['cpu'],default='cpu');p.add_argument('--evidence',required=True);p.add_argument('nodes',nargs='*');a=p.parse_args()
    output=outside_output(a.evidence);lock,_=check();nodes=select(lock,a.nodes or json.loads((ROOT/'support/suites.json').read_text())['cpu']);record=dict(kind='official-tests',nodes=nodes,backend=a.backend,device=a.device,upstream_commit=lock['commit']);e=Evidence();code=1
    os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD']='1';os.environ.pop('PYTEST_ADDOPTS',None);os.environ.pop('PYTEST_PLUGINS',None);sys.dont_write_bytecode=True
    try:
        with runtime_context(a.backend,a.device) as (_,_,identity):
            record.update(identity)
            import pytest
            with tempfile.TemporaryDirectory(prefix='safetensors-tests-',dir=output.parent) as temp:
                shutil.copytree(ROOT/'upstream/snapshot/bindings/python/tests',Path(temp)/'tests')
                shutil.copy2(ROOT/'upstream/snapshot/bindings/python/pyproject.toml',Path(temp)/'pyproject.toml')
                os.chdir(temp)
                code=int(pytest.main(['-q','-c','pyproject.toml','-p','no:cacheprovider',*nodes],plugins=[e]))
            if code==0 and not passed_nodes(e.reports):code=1
        record.update(identity)
    except Exception as error:
        code=1
        record['error']=type(error).__name__+': '+str(error);print(record['error'],file=sys.stderr)
    finally:
        record.update(exit_code=code,reports=e.reports,passed_nodes=passed_nodes(e.reports),collected=e.collected,collection_errors=e.collection_errors)
        with output.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
    return code
if __name__=='__main__':raise SystemExit(main())
