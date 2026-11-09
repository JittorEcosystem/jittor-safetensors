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
    import support_matrix as module
    matrix,details=render([],en)
    assert matrix.index('#unit-tests')<matrix.index('#roundtrip')
    for ident in ['unit-tests','roundtrip']:assert f'id="{ident}"' in details
    assert 'CUDA' in matrix and 'Ascend' in matrix
    expected=sum(1 for ident,kind in module.TASKS for device in module.DEVICES
                 if module.status([],kind,device,en)==('Unverified' if en else '未验证'))
    assert matrix.count('Unverified' if en else '未验证')==expected
@pytest.mark.parametrize('kind',['metadata','conversion'])
def test_host_side_tasks_are_not_applicable_on_accelerators(kind):
    import support_matrix as module
    for device in ('cuda','rocm','ascend'):
        assert module.status([],kind,device)==('不适用')
        assert module.status([],kind,device,True)=='Not applicable'
    assert module.status([],'roundtrip','cuda')=='未验证'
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
    import support_matrix as module
    runs=json.loads((ROOT/'support/results.json').read_text())['runs']
    matrix,details=render(runs)
    expected=sum(1 for ident,kind in module.TASKS for device in module.DEVICES if module.status(runs,kind,device)=='部分验证')
    assert matrix.count('[部分验证]')==expected
    selected=max(len(set(run['nodes'])) for run in runs if run['kind']=='official-tests' and run['backend']=='jittor' and run['device']=='cpu')
    assert f'{selected} 个选定节点' in matrix
    assert '/docs/source/index.mdx#usage)' in matrix
    assert details.index('## 单测')<details.index('## 执行摘要')
    assert all(f'id="execution-{i}"' in details for i in range(len(runs)))
    for run in runs:
        for node in run.get('nodes',[]):assert node in details


KIND_FIELDS={
    'roundtrip':dict(shape=[12],dtype='float32',seed=0,payload_sha256='a',payload_bytes=16,median_seconds=0.1),
    'partial-loading':dict(keys=['a'],slice_name='a',slice_shape=[2],slice_sha256='s',full_shape=[4],tensor_sha256='t',file_sha256='f',file_bytes=10,exact=True),
    'shared-weights':dict(saved_keys=['a.weight'],metadata={'b.weight':'a.weight'},reload_exact=True,forward_equal=True,storage_shared=True,file_sha256='f',file_bytes=10),
    'metadata':dict(header_sha256='h',header_bytes=10,tensor_count=1,dtype_counts={'F32':1},params=1,metadata={'format':'pt'},model_sha256='m',model_bytes=10,requests=2,fetched_bytes=10,local_matches=True),
    'conversion':dict(tensor_count=1,params=1,values_sha256='v',converted_values_sha256='v',exact=True,model_sha256='m',model_bytes=10,bin_bytes=10,output_bytes=10),
    'loading-benchmark':dict(tensor_count=1,params=1,dtype='float32',warmup=1,iterations=1,safetensors_median=0.1,pytorch_median=0.2,speedup=2.0,safetensors_seconds=[0.1],pytorch_seconds=[0.2],tensors_verified=1,model_sha256='m',model_bytes=10),
}


@pytest.mark.parametrize('kind',sorted(KIND_FIELDS))
def test_workflow_needs_a_matching_native_reference(kind):
    import support_matrix as module
    fields=KIND_FIELDS[kind]
    jittor=dict(kind=kind,backend='jittor',device='cpu',exit_code=0,placement={'input':'cpu','output':'cpu'},**fields)
    native=dict(kind=kind,backend='torch',device='cpu',exit_code=0,placement={'input':'cpu','output':'cpu'},**fields)
    assert status([jittor,native],kind,'cpu')=='验证'
    assert status([jittor,native],kind,'cpu',True)=='Verified'
    assert status([jittor],kind,'cpu')=='未验证'
    mismatched=dict(native);mismatched[module.MATCH_KEYS[kind][0]]='different'
    assert status([jittor,mismatched],kind,'cpu')=='未验证'


def test_hardware_absent_devices_are_unverified_and_non_blocking():
    import support_matrix as module
    assert module.status([], 'official-tests', 'cuda')=='不适用'
    assert module.status([], 'metadata', 'cuda')=='不适用'
    assert module.status([], 'roundtrip', 'rocm')=='未验证'
    assert module.status([], 'roundtrip', 'ascend', True)=='Unverified'
    assert module.status([], 'roundtrip', 'cuda')=='未验证'
    _,details=module.render([],False)
    assert '无可用 AMD ROCm 硬件' in details


def test_workflow_evidence_must_place_output_on_recorded_device():
    lock,_=upstream.check()
    record=dict(kind='partial-loading',backend='torch',device='cpu',exit_code=0,
                placement={'input':'cpu','output':'cuda'},upstream_commit=lock['commit'],
                upstream_files_sha256=lock['wheel']['files'],versions={'safetensors':lock['version']},
                **KIND_FIELDS['partial-loading'])
    with pytest.raises(ValueError,match='placement'):validate(record,lock)


def test_workflow_scope_is_rendered_for_every_tutorial():
    for kind in sorted(KIND_FIELDS):
        run=dict(kind=kind,backend='torch',device='cpu',exit_code=0,hardware='cpu',
                 versions={'safetensors':'0.8.0','torch':'2.0.2'},
                 placement={'input':'cpu','output':'cpu'},**KIND_FIELDS[kind])
        matrix,details=render([run],False)
        assert f'<a id="execution-0"></a>' in details
        assert 'exit 0' in details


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
        assert dependencies[name].split('#')[0] == 'https://codeload.github.com/Jittor/jittor/tar.gz/'+commit,name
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


def test_evidence_merge_replaces_one_selected_configuration():
    from collect_evidence import merge
    old=[dict(kind='roundtrip',backend='jittor',device='cpu',shape=[1]),
         dict(kind='roundtrip',backend='torch',device='cpu',shape=[1])]
    new=[dict(kind='shared-weights',backend='jittor',device='cuda',shape=[3]),
         dict(kind='roundtrip',backend='jittor',device='cpu',shape=[2])]
    merged=merge(old,new)
    assert [run['shape'] for run in merged]==[[2],[1],[3]]
    assert merged[0] is new[1] and merged[2] is new[0]
    assert merged[1] is old[1]


def test_validation_names_the_integration_compat_source():
    import support_matrix as module
    run=dict(kind='shared-weights',backend='jittor',device='cpu',exit_code=0,hardware='cpu',
             versions={'safetensors':'0.8.0','torch':'2.0.2'},placement={'input':'cpu','output':'cpu'},
             framework_commit='f'*40,compat_commit='b7b64aa9bfe456a7f7acabbdd5d8b2171c6d77a5',
             **KIND_FIELDS['shared-weights'])
    for en in (False,True):
        _,details=module.render([run],en)
        assert f"Jittor/jittor#{module.INTEGRATION['number']}" in details
        assert module.INTEGRATION['branch'] in details
        assert 'b7b64aa' in details


@pytest.mark.parametrize('path',sorted((ROOT/'examples').glob('*/run.py')),ids=lambda p:p.parent.name)
def test_example_workflow_accepts_the_runner_arguments(path):
    import importlib.util,inspect
    spec=importlib.util.spec_from_file_location('example_'+path.parent.name.replace('-','_'),path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    signature=inspect.signature(module.workflow)
    variadic=any(p.kind is inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values())
    for keyword in ('torch','jt','device','workdir','model','warmup','iterations'):
        if keyword in signature.parameters or variadic:continue
        raise AssertionError(str(path)+' does not accept '+keyword)
