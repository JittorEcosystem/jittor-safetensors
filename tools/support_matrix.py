"""Generate compact support and readable validation from locked execution records."""
import argparse,json
from upstream_inventory import ROOT,check
from run_upstream_tests import passed_nodes
import framework_identity
TASK_SOURCES = {
    'roundtrip': 'docs/source/index.mdx#usage',
    'partial-loading': 'docs/source/index.mdx#load-tensors',
    'shared-weights': 'docs/source/torch_shared_tensors.mdx',
    'metadata': 'docs/source/metadata_parsing.mdx',
    'conversion': 'docs/source/convert-weights.md',
    'loading-benchmark': 'docs/source/speed.mdx',
}
TASKS = [('unit-tests', 'official-tests'), ('roundtrip', 'roundtrip')] + [
    (key, key) for key in TASK_SOURCES if key != 'roundtrip']
DEVICE_NAMES=['CPU','NVIDIA / CUDA','AMD / ROCm','Ascend']
DEVICES=['cpu','cuda','rocm','ascend']
def validate(record,lock):
    if record['upstream_commit']!=lock['commit'] or record.get('upstream_files_sha256')!=lock['wheel']['files']:raise ValueError('evidence source mismatch')
    if record.get('versions',{}).get('safetensors')!=lock['version']:raise ValueError('evidence upstream version mismatch')
    if record['device']!='cpu' or record['backend'] not in ('jittor','torch'):raise ValueError('unadmitted execution recipe')
    if record['backend']=='jittor':
        if record.get('framework_payload_sha256')!=framework_identity.expected_digests():raise ValueError('framework runtime payload differs')
        config=json.loads((ROOT/'compatibility.json').read_text())
        if record.get('compat_commit')!=config['framework'].get('compat_commit',config['framework']['commit']):raise ValueError('compat source mismatch')
        if record.get('framework_commit')!=config['framework']['commit']:raise ValueError('framework source mismatch')
        if type(record.get('fallback_before')) is not int or record.get('fallback_after')!=record['fallback_before']:raise ValueError('missing or increased fallback counters')
    if record['kind']=='official-tests':
        if record.get('passed_nodes')!=passed_nodes(record['reports']):raise ValueError('test summary differs from actual phases')
        for node in record['nodes']:
            if 'bindings/python/'+node.split('::')[0] not in lock['files']:raise ValueError('unlocked test evidence')
        if record['exit_code']==0 and not record['passed_nodes']:raise ValueError('no actual passing call')
        if any(not any(node==selector or node.startswith(selector+'::') or node.startswith(selector+'[') for selector in record['nodes']) for node in record.get('collected',[])):raise ValueError('collected nodes exceed selection')
    if record['kind']=='roundtrip' and record['exit_code']==0:
        if record.get('placement')!={'input':'cpu','output':'cpu'} or not record.get('payload_sha256'):raise ValueError('roundtrip placement/correctness absent')

def status(runs,kind,device,en=False):
    rows=[r for r in runs if r['kind']==kind and r['backend']=='jittor' and r['device']==device]
    if not rows:return 'Unverified' if en else '未验证'
    if any(r['exit_code']!=0 for r in rows):return 'Failed selected configuration' if en else '选定配置失败'
    # Only a matched native roundtrip establishes bounded value equivalence.
    for r in rows:
        refs=[q for q in runs if q['backend']=='torch' and q['device']==device and q['kind']==kind and q['exit_code']==0]
        if kind=='roundtrip' and any(all(r.get(k)==q.get(k) for k in ['shape','dtype','seed','payload_sha256','payload_bytes']) for q in refs):return 'Partially verified' if en else '部分验证'
        if kind=='official-tests' and r['passed_nodes'] and sorted(r['passed_nodes'])==sorted(r['collected']) and any(r['nodes']==q['nodes'] and r['passed_nodes']==q['passed_nodes'] for q in refs):return 'Partially verified' if en else '部分验证'
    return 'Unverified' if en else '未验证'

def render(runs,en=False,host=None):
    suffix='.en' if en else ''
    names=json.loads((ROOT/'support/tasks.json').read_text())
    if set(names)!={key for key,_ in TASKS}:raise ValueError('Task names differ from the fixed task inventory')
    lock=json.loads((ROOT/'upstream/lock.json').read_text())
    source='docs/source/index.mdx'
    if source not in lock['files']:raise ValueError('Official save/load tutorial is not source-locked')
    for path in TASK_SOURCES.values():
        if path.split('#')[0] not in lock['files']:
            raise ValueError('Task tutorial is not source-locked: ' + path)
    tutorial=lock['repository']+'/blob/'+lock['commit']+'/'+source
    matrix=['# '+('Feature and hardware support' if en else '功能与芯片支持'),'','[中文](support.md) · [English](support.en.md)','',
            'Tasks are ordered by recommended implementation priority; start from the top. Click a device status to see selected configurations and results.' if en else '按建议实施优先级排序，先从上面的任务开始。点击芯片状态查看已测配置与结果。','',
            f'[Validation records](validation{suffix}.md) · [Acceptance and reproduction](testing{suffix}.md#acceptance)' if en else '[验证记录](validation.md) · [验收标准与复现方法](testing.md#acceptance)','',
            '| '+('Task' if en else '任务')+' | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |','|---|---|---|---|---|']
    details=['# '+('Validation records' if en else '验证记录'),'','[中文](validation.md) · [English](validation.en.md)','',
             'Tasks are ordered by recommended implementation priority; start from the top. Representative configurations and results by task and device.' if en else '按建议实施优先级排序，先从上面的任务开始。按任务和芯片查看代表配置与验证结果。','',
             f'[Testing](testing{suffix}.md) · [Support](support{suffix}.md)','']
    kinds=dict(TASKS)
    for ident in ['unit-tests',*(key for key in names if key!='unit-tests')]:
        kind=kinds[ident]
        title=names[ident]
        if set(title)!={'zh','en'} or any(not isinstance(v,str) or not v.strip() or any(c in v for c in '\n|[]<>') for v in title.values()):raise ValueError('Invalid bilingual task name')
        name=title['en' if en else 'zh']
        task_source = TASK_SOURCES.get(ident, source)
        url=f'testing{suffix}.md' if ident=='unit-tests' else lock['repository']+'/blob/'+lock['commit']+'/'+task_source
        cells=[]
        for device in DEVICES:
            cell=f'[{status(runs,kind,device,en)}](validation{suffix}.md#{ident})'
            chosen=[r for r in runs if r['kind']==kind and r['backend']=='jittor' and r['device']==device]
            if chosen and status(runs,kind,device,en)==('Partially verified' if en else '部分验证'):
                n=len({node for r in chosen for node in r.get('passed_nodes',[])}) if ident=='unit-tests' else len(chosen)
                cell+='<br>'+str(n)+(' selected nodes' if en and ident=='unit-tests' else ' selected configurations' if en else ' 个选定节点' if ident=='unit-tests' else ' 个选定配置')
            cells.append(cell)
        matrix.append('| ['+name+']('+url+') | '+' | '.join(cells)+' |')
        details += [f'<a id="{ident}"></a>','',f'## {name}','']
        if ident!='unit-tests':details += [f"[{'Official example' if en else '官方示例'}]({url})",'']
        details += ['| '+('Device | Selected scope | Result | Evidence | Not covered' if en else '设备 | 选定范围 | 结果 | 证据 | 未覆盖范围')+' |','|---|---|---|---|---|']
        for device,label in zip(DEVICES,DEVICE_NAMES):
            chosen=[(i,r) for i,r in enumerate(runs) if r['kind']==kind and r['backend']=='jittor' and r['device']==device]
            if not chosen:
                details.append('| '+label+' | '+('No configuration recorded | Unverified | — | Unverified' if en else '尚未登记配置 | 未验证 | — | 未验证')+' |');continue
            selected=[];links=[]
            for i,r in chosen:
                selected.append((str(len(r['passed_nodes']))+(' selected nodes' if en else ' 个选定节点')) if kind=='official-tests' else f"{r['dtype']}, {r['shape']}, {r['payload_bytes']} bytes")
                links.append(f"[{'Execution result' if en else '执行结果'}](#execution-{i})")
            details.append('| '+label+' | '+'; '.join(selected)+' | '+status(runs,kind,device,en)+' | '+'<br>'.join(links)+' | '+('Other configurations' if en else '其他配置')+' |')
        details.append('')
    details += ['<a id="execution-results"></a>','','## '+('Execution summary' if en else '执行摘要'),'']
    if host:details += [('Host tooling: ' if en else '维护工具检查：')+str(host['passed'])+(' passed.' if en else ' 项通过。'),'']
    for i,r in enumerate(runs):
        backend='Jittor' if r['backend']=='jittor' else 'Native PyTorch'
        details += [f'<a id="execution-{i}"></a>','',f'### {backend} / {r["hardware"]} / {r["device"].upper()}','',
                    ('Versions: ' if en else '版本：')+f"Safetensors {r['versions']['safetensors']}; Torch API {r['versions']['torch']}.",'']
        if r['backend']=='jittor':details += [('Sources: ' if en else '源码：')+f"Jittor `{r['framework_commit']}`; jittor-compat `{r['compat_commit']}`.",'']
        if r['kind']=='official-tests':
            details += [('Selected nodes:' if en else '选定节点：'),'']+['- `'+n+'`' for n in r['nodes']]+['',('Result: ' if en else '结果：')+str(len(r['passed_nodes']))+(' passed; exit code ' if en else ' 项通过；退出码 ')+str(r['exit_code'])+'.','']
            for report in r['reports']:
                if report['outcome']!='passed':details += [f'- `{report["nodeid"]}`: {report["when"]} {report["outcome"]}.']
        else:
            details += [('Selected configuration: ' if en else '选定配置：')+f"{r['dtype']}, {r['shape']}, seed {r['seed']}, warmup {r['warmup']}, iterations {r['iterations']}.",'',
                        ('Result: ' if en else '结果：')+f"exit {r['exit_code']}; "+(f"median {r['median_seconds']:.6g} s; exact roundtrip." if r['exit_code']==0 else r.get('error','failed')),'']
        details += [('Evidence: fixed upstream payload checked before and after execution; '+('zero Jittor fallback.' if r['backend']=='jittor' else 'independent native Torch runtime.') if en else '证据：执行前后校验固定上游完整文件；'+('Jittor fallback 无增加。' if r['backend']=='jittor' else '独立原生 Torch 环境。')),'']
    return '\n'.join(matrix).rstrip()+'\n','\n'.join(details).rstrip()+'\n'

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--write',action='store_true');a=p.parse_args();lock,_=check();results=json.loads((ROOT/'support/results.json').read_text());runs=results['runs']
    for r in runs:validate(r,lock)
    for en in [False,True]:
        for name,text in zip(['support','validation'],render(runs,en,results.get('host'))):
            path=ROOT/'docs'/(name+('.en' if en else '')+'.md')
            if a.write:path.write_text(text)
            elif path.read_text()!=text:raise ValueError('generated page stale: '+str(path))
if __name__=='__main__':main()
