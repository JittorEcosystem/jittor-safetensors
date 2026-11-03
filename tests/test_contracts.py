import copy,importlib.util,json,sys
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import upstream_inventory as upstream
from run_upstream_tests import passed_nodes,select
from _runtime import validate_owner,outside_output
from support_matrix import render,status,validate

def test_snapshot_and_catalog():upstream.check()
@pytest.mark.parametrize('mutation',['add','delete','change'])
def test_exact_inventory(tmp_path,mutation):
    p=tmp_path/'a.py';p.write_text('one');original=upstream.inventory(tmp_path)
    if mutation=='add':(tmp_path/'b.py').write_text('new')
    elif mutation=='delete':p.unlink()
    else:p.write_text('two')
    assert upstream.inventory(tmp_path)!=original

def test_symlink_rejected(tmp_path):
    (tmp_path/'a').write_text('a');(tmp_path/'b').symlink_to(tmp_path/'a')
    with pytest.raises(ValueError):upstream.inventory(tmp_path)
@pytest.mark.parametrize('phase',['setup','call','teardown'])
@pytest.mark.parametrize('outcome',['failed','skipped'])
def test_failed_or_skipped_phase_not_pass(phase,outcome):
    rs=[dict(nodeid='x',when=k,outcome=outcome if k==phase else 'passed') for k in ['setup','call','teardown']]
    assert passed_nodes(rs)==[]
def test_xpass_not_pass():assert passed_nodes([dict(nodeid='x',when=k,outcome='passed',wasxfail='reason') for k in ['setup','call','teardown']])==[]
def test_passing_phases():assert passed_nodes([dict(nodeid='x',when=k,outcome='passed') for k in ['setup','call','teardown']])==['x']
def test_select_unknown():
    with pytest.raises(ValueError):select({'files':{}},['tests/missing.py'])
def test_output_checkout_rejected():
    with pytest.raises(ValueError):outside_output(ROOT/'out.json')
def test_output_overwrite_rejected(tmp_path):
    f=tmp_path/'out.json';f.write_text('original')
    with pytest.raises(FileExistsError):outside_output(f)
def test_backend_owner_mismatch():
    class Var:pass
    class JT:pass
    JT.Var=Var
    class Torch:Tensor=Var
    with pytest.raises(RuntimeError):validate_owner(Torch,'torch',JT)
def test_native_never_grants_candidate():
    assert status([dict(kind='official-tests',backend='torch',device='cpu',exit_code=0)],'official-tests','cpu')=='未验证'
def test_selected_failure_not_partial():
    assert status([dict(kind='official-tests',backend='jittor',device='cpu',exit_code=1)],'official-tests','cpu')=='选定配置失败'
@pytest.mark.parametrize('en',[False,True])
def test_template_anchors_and_order(en):
    matrix,details=render([],en)
    assert matrix.index('#unit-tests')<matrix.index('#roundtrip')
    for ident in ['unit-tests','roundtrip']:assert f'id="{ident}"' in details
    assert 'CUDA' in matrix and 'Ascend' in matrix
    assert matrix.count('Unverified' if en else '未验证')==4 * len(__import__('support_matrix').TASKS)
@pytest.mark.parametrize('key',['upstream_commit','upstream_files_sha256'])
def test_mismatched_evidence_rejected(key):
    lock,_=upstream.check();r=dict(upstream_commit=lock['commit'],upstream_files_sha256=lock['wheel']['files']);r[key]='bad'
    with pytest.raises(ValueError):validate(r,lock)
def test_committed_records_validate():
    lock,_=upstream.check()
    for r in json.loads((ROOT/'support/results.json').read_text())['runs']:validate(r,lock)

def test_post_run_identity_failure_returns_failure(tmp_path,monkeypatch):
    from contextlib import contextmanager
    import types
    import run_upstream_tests as runner
    @contextmanager
    def context(*args):
        yield None,None,{}
        raise RuntimeError('source changed after test')
    def fake_pytest(args,plugins):
        plugins[0].reports=[dict(nodeid='x',when=k,outcome='passed') for k in ['setup','call','teardown']]
        return 0
    monkeypatch.setattr(runner,'runtime_context',context)
    monkeypatch.setitem(sys.modules,'pytest',types.SimpleNamespace(main=fake_pytest))
    out=tmp_path/'post-run.json'
    monkeypatch.setattr(sys,'argv',['runner','--backend','torch','--evidence',str(out)])
    monkeypatch.chdir(tmp_path)
    assert runner.main()==1
    record=json.loads(out.read_text());assert record['exit_code']==1 and 'source changed' in record['error']


def test_duplicate_phase_does_not_pass():
    rows=[dict(nodeid='x',when=k,outcome='passed') for k in ['setup','call','call','teardown']]
    assert passed_nodes(rows)==[]

@pytest.mark.parametrize('mutation',['added','missing','changed'])
def test_framework_payload_changes_are_detected(tmp_path,mutation,monkeypatch):
    import framework_identity
    import types
    package=tmp_path/'installed/jittor';package.mkdir(parents=True)
    p=package/'kernel.cc';p.write_text('original')
    expected=framework_identity.payload(package)
    (tmp_path/'support').mkdir()
    (tmp_path/'support/framework-runtime.json').write_text(json.dumps({'jittor':{'commit':'fixed','files':expected}}))
    monkeypatch.setattr(framework_identity,'ROOT',tmp_path)
    monkeypatch.setattr(framework_identity.metadata,'distribution',lambda _:types.SimpleNamespace(locate_file=lambda _:package))
    assert framework_identity.verify({'jittor':'fixed'})
    if mutation=='added':(package/'extra.py').write_text('unexpected')
    elif mutation=='missing':p.unlink()
    else:p.write_text('changed')
    with pytest.raises(RuntimeError,match='added, missing or changed'):framework_identity.verify({'jittor':'fixed'})


def test_measured_subset_uses_partial_status_and_source_link():
    runs=json.loads((ROOT/'support/results.json').read_text())['runs']
    matrix,details=render(runs)
    assert matrix.count('[部分验证]')==2
    assert '3 个选定节点' in matrix
    assert '/docs/source/index.mdx#usage)' in matrix
    assert details.index('## 单测')<details.index('## 执行摘要')
    assert all(f'id="execution-{i}"' in details for i in range(len(runs)))
    for run in runs:
        for node in run.get('nodes',[]):assert node in details


def test_task_names_require_complete_bilingual_mapping(tmp_path,monkeypatch):
    import support_matrix as module
    import shutil
    (tmp_path/'support').mkdir()
    shutil.copytree(ROOT/'upstream',tmp_path/'upstream')
    (tmp_path/'support/tasks.json').write_text('{}')
    monkeypatch.setattr(module,'ROOT',tmp_path)
    with pytest.raises(ValueError,match='Task names'):module.render([])


def test_candidate_install_recipe_matches_core_and_compat_payload_locks():
    import re
    recipe=(ROOT/'pyproject.toml').read_text()
    dependencies=dict(re.findall(r'"(jittor(?:-compat)?) @ ([^"]+)"',recipe))
    config=json.loads((ROOT/'compatibility.json').read_text())['framework']
    payloads=json.loads((ROOT/'support/framework-runtime.json').read_text())
    expected={'jittor':config['commit'],'jittor-compat':config['compat_commit']}
    assert set(dependencies)==set(expected)
    for name,commit in expected.items():
        assert dependencies[name].split('#')[0].endswith('/'+commit+'.zip'),name
        assert payloads[name]['commit']==commit,name
        assert ('#subdirectory=compat' in dependencies[name])==(name=='jittor-compat')


@pytest.mark.parametrize('en',[False,True])
def test_task_priority_comes_from_names_order_with_unit_tests_first(tmp_path,monkeypatch,en):
    import support_matrix as module
    (tmp_path/'support').mkdir();(tmp_path/'upstream').mkdir()
    lock=json.loads((ROOT/'upstream/lock.json').read_text())
    (tmp_path/'upstream/lock.json').write_text(json.dumps(lock))
    names={'extra':{'zh':'优先任务','en':'Priority task'},
           'roundtrip':{'zh':'序列化','en':'Serialization'},
           'unit-tests':{'zh':'单测','en':'Unit tests'}}
    (tmp_path/'support/tasks.json').write_text(json.dumps(names))
    monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setattr(module,'TASKS',[('unit-tests','official-tests'),('roundtrip','roundtrip'),('extra','roundtrip')])
    matrix,ledger=module.render([],en)
    suffix='.en' if en else ''
    order=['unit-tests','extra','roundtrip']
    positions=[matrix.index('](validation'+suffix+'.md#'+key+')') for key in order]
    assert positions==sorted(positions)
    positions=[ledger.index('<a id="'+key+'"></a>') for key in order]
    assert positions==sorted(positions)
    wording='recommended implementation priority' if en else '建议实施优先级'
    assert wording in matrix and wording in ledger


def test_independent_tutorial_tasks_do_not_inherit_roundtrip_evidence():
    import support_matrix as module
    matrix, details = module.render([], False)
    expected = {'roundtrip', 'partial-loading', 'shared-weights', 'metadata', 'conversion', 'loading-benchmark'}
    assert set(module.TASK_SOURCES) == expected
    for task in expected:
        assert f'id="{task}"' in details
    run = {'kind': 'roundtrip', 'backend': 'jittor', 'device': 'cpu', 'exit_code': 0}
    for task in expected - {'roundtrip'}:
        assert module.status([run], task, 'cpu', True) == 'Unverified'
    lock = json.loads((ROOT / 'upstream/lock.json').read_text())
    for source in module.TASK_SOURCES.values():
        assert source.split('#')[0] in lock['files']
