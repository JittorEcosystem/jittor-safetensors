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
# The pinned compat candidate is the head of an open Jittor PR. Generated pages
# say so instead of implying the fix is already part of a release.
PENDING_COMPAT = {
    'url': 'https://github.com/Jittor/jittor/pull/18068',
    'number': 18068,
    'commit': '743419bd64027b9b1c3873194327d5749f6e0347',
    'tasks': {'shared-weights'},
}
# Devices a tutorial can actually exercise. Metadata parsing and format
# conversion are host-side file operations; the workflows reject other devices.
APPLICABLE_DEVICES = {'metadata': ('cpu',), 'conversion': ('cpu',)}
# Precise residue per task. "Other configurations" alone hid why a gap exists.
UNCOVERED = {
    'unit-tests': ('其余官方测试、分布式/多进程节点；未选该设备的官方节点',
                   'Remaining official tests, distributed/multi-process nodes; official nodes not selected on this device'),
    'roundtrip': ('其他 dtype、规模与后端配置', 'Other dtypes, sizes and backend configurations'),
    'partial-loading': ('其他切片、dtype 与后端配置', 'Other slices, dtypes and backend configurations'),
    'shared-weights': ('依赖 Jittor/jittor#18068（未合并）；其他模型结构与后端',
                       'Depends on Jittor/jittor#18068 (unmerged); other model structures and backends'),
    'metadata': ('其他检查点与元数据变体；非 CPU 设备不适用（主机侧解析）',
                 'Other checkpoints and metadata variants; non-CPU devices are not applicable (host-side parsing)'),
    'conversion': ('其他检查点与源格式；非 CPU 设备不适用（主机侧转换）',
                   'Other checkpoints and source formats; non-CPU devices are not applicable (host-side conversion)'),
    'loading-benchmark': ('其他规模与后端的性能门槛（仅记录实测，未声明目标）',
                          'Performance thresholds for other sizes and backends (measurements recorded, no target declared)'),
}
EVIDENCE_KEYS = {
    'roundtrip': ['shape','dtype','seed','payload_sha256','payload_bytes','median_seconds','placement'],
    'partial-loading': ['keys','slice_name','slice_shape','slice_sha256','full_shape','tensor_sha256','file_sha256','file_bytes','exact','placement'],
    'shared-weights': ['saved_keys','metadata','reload_exact','forward_equal','storage_shared','file_sha256','file_bytes','placement'],
    'metadata': ['header_sha256','header_bytes','tensor_count','dtype_counts','params','metadata','model_sha256','model_bytes','requests','fetched_bytes','local_matches','placement'],
    'conversion': ['tensor_count','params','values_sha256','converted_values_sha256','exact','model_sha256','model_bytes','bin_bytes','output_bytes','placement'],
    'loading-benchmark': ['tensor_count','params','dtype','safetensors_median','pytorch_median','safetensors_seconds','pytorch_seconds','tensors_verified','model_sha256','model_bytes','placement'],
}
# A selected configuration only counts when the independent native run agrees on
# every correctness field; timings are recorded but never claimed equivalent.
MATCH_KEYS = {
    'roundtrip': ['shape','dtype','seed','payload_sha256','payload_bytes'],
    'partial-loading': ['keys','slice_name','slice_shape','slice_sha256','full_shape','tensor_sha256','file_sha256','file_bytes','exact'],
    'shared-weights': ['saved_keys','metadata','reload_exact','forward_equal','storage_shared'],
    'metadata': ['model_sha256','header_sha256','header_bytes','tensor_count','dtype_counts','params','metadata','local_matches'],
    'conversion': ['model_sha256','tensor_count','params','values_sha256','converted_values_sha256','exact'],
    'loading-benchmark': ['model_sha256','tensor_count','params','dtype','tensors_verified','placement'],
}
CORRECTNESS = {'reload_exact':True,'forward_equal':True,'storage_shared':True,'local_matches':True,'exact':True}
def validate(record,lock):
    if record['upstream_commit']!=lock['commit'] or record.get('upstream_files_sha256')!=lock['wheel']['files']:raise ValueError('evidence source mismatch')
    if record.get('versions',{}).get('safetensors')!=lock['version']:raise ValueError('evidence upstream version mismatch')
    if record['device'] not in ('cpu','cuda') or record['backend'] not in ('jittor','torch'):raise ValueError('unadmitted execution recipe')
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
        return
    if record['kind'] not in EVIDENCE_KEYS:raise ValueError('unadmitted evidence kind')
    if record['exit_code']!=0:return
    missing=[key for key in EVIDENCE_KEYS[record['kind']] if key not in record]
    if missing:raise ValueError('evidence fields absent: '+','.join(missing))
    if record['placement'].get('output')!=record['device']:raise ValueError('evidence placement differs from device')
    for key,expected in CORRECTNESS.items():
        if key in record and record[key] is not expected:raise ValueError('failed correctness assertion: '+key)

def matched_reference(run,runs):
    keys=MATCH_KEYS[run['kind']]
    return any(ref['backend']=='torch' and ref['device']==run['device'] and ref['kind']==run['kind'] and ref['exit_code']==0 and all(run.get(key)==ref.get(key) for key in keys) for ref in runs)

def status(runs,kind,device,en=False):
    if device not in APPLICABLE_DEVICES.get(kind,DEVICES):return 'Not applicable' if en else '不适用'
    rows=[r for r in runs if r['kind']==kind and r['backend']=='jittor' and r['device']==device]
    if not rows:return 'Unverified' if en else '未验证'
    if any(r['exit_code']!=0 for r in rows):return 'Failed selected configuration' if en else '选定配置失败'
    for r in rows:
        if kind=='official-tests':
            refs=[q for q in runs if q['backend']=='torch' and q['device']==device and q['kind']==kind and q['exit_code']==0]
            if r['passed_nodes'] and sorted(r['passed_nodes'])==sorted(r['collected']) and any(r['nodes']==q['nodes'] and r['passed_nodes']==q['passed_nodes'] for q in refs):return 'Partially verified' if en else '部分验证'
        elif matched_reference(r,runs):return 'Partially verified' if en else '部分验证'
    return 'Unverified' if en else '未验证'

def scope(r,en):
    kind=r['kind']
    if kind=='official-tests':return str(len(r.get('passed_nodes',[])))+(' selected nodes' if en else ' 个选定节点')
    if kind=='roundtrip':return f"{r['dtype']}, {r['shape']}, {r['payload_bytes']} bytes"
    if kind=='partial-loading':return (f"{len(r['keys'])} tensors, slice {r['slice_shape']}, {r['file_bytes']} bytes" if en else f"{len(r['keys'])} 个张量，切片 {r['slice_shape']}，{r['file_bytes']} 字节")
    if kind=='shared-weights':return (f"tied Linear, {len(r['saved_keys'])} saved keys, {r['file_bytes']} bytes" if en else f"共享 Linear，保存 {len(r['saved_keys'])} 个键，{r['file_bytes']} 字节")
    if kind=='metadata':return (f"{r['tensor_count']} tensors, {r['header_bytes']}-byte header" if en else f"{r['tensor_count']} 个张量，头部 {r['header_bytes']} 字节")
    if kind=='conversion':return (f"{r['tensor_count']} tensors, {r['params']} params, {r['bin_bytes']}→{r['output_bytes']} bytes" if en else f"{r['tensor_count']} 个张量，{r['params']} 参数，{r['bin_bytes']}→{r['output_bytes']} 字节")
    if kind=='loading-benchmark':return (f"{r['tensor_count']} tensors, {r['params']} params, warmup {r['warmup']}, iterations {r['iterations']}" if en else f"{r['tensor_count']} 个张量，{r['params']} 参数，预热 {r['warmup']}，迭代 {r['iterations']}")

def result_text(r,en):
    if r['exit_code']!=0:return ('error: ' if en else '失败：')+str(r.get('error','failed'))
    kind=r['kind']
    if kind=='roundtrip':return f"exit 0; median {r['median_seconds']:.6g} s; " + ('exact roundtrip.' if en else '精确往返。')
    if kind=='partial-loading':return f"exit 0; slice {r['slice_shape']} " + ('matches the full tensor; exact.' if en else '与完整张量一致；精确。')
    if kind=='shared-weights':return f"exit 0; saved {r['saved_keys']}; alias " + ('restored and forward outputs equal.' if en else '恢复且前向输出一致。')
    if kind=='metadata':return f"exit 0; {r['requests']} range requests, {r['fetched_bytes']} bytes fetched; " + ('header matches the local file.' if en else '头部与本地文件一致。')
    if kind=='conversion':return f"exit 0; {r['values_sha256'][:16]}…; " + ('converted values exact.' if en else '转换后的值精确一致。')
    if kind=='loading-benchmark':return f"exit 0; safetensors {r['safetensors_median']:.6g} s, pytorch {r['pytorch_median']:.6g} s, {r['speedup']:.2f}×; " + ('placement verified.' if en else '设备放置已验证。')
    return f"exit 0; {r.get('summary','recorded')}."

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
                if device not in APPLICABLE_DEVICES.get(kind,DEVICES):
                    details.append('| '+label+' | '+('Not applicable | Not applicable | — | Not applicable' if en else '不适用 | 不适用 | — | 不适用')+' |');continue
                details.append('| '+label+' | '+('No configuration recorded | Unverified | — | Not executed on this device' if en else '尚未登记配置 | 未验证 | — | 尚未在该设备执行')+' |');continue
            selected=[];links=[]
            for i,r in chosen:
                selected.append(scope(r,en))
                links.append(f"[{'Execution result' if en else '执行结果'}](#execution-{i})")
            details.append('| '+label+' | '+'; '.join(selected)+' | '+status(runs,kind,device,en)+' | '+'<br>'.join(links)+' | '+UNCOVERED[ident][1 if en else 0]+' |')
        details.append('')
        if ident in PENDING_COMPAT['tasks']:
            details += [('> Requires the jittor-compat fix from ' if en else '> 依赖 ')+f"[Jittor/jittor#{PENDING_COMPAT['number']}]({PENDING_COMPAT['url']})"+(' (assumed to merge); pinned to `743419b` until then.' if en else ' 的 jittor-compat 修复（假定合并）；在此之前固定到 `743419b`。'),'']
    details += ['<a id="execution-results"></a>','','## '+('Execution summary' if en else '执行摘要'),'']
    if host:details += [('Host tooling: ' if en else '维护工具检查：')+str(host['passed'])+(' passed.' if en else ' 项通过。'),'']
    for i,r in enumerate(runs):
        backend='Jittor' if r['backend']=='jittor' else 'Native PyTorch'
        details += [f'<a id="execution-{i}"></a>','',f'### {backend} / {r["hardware"]} / {r["device"].upper()}','',
                    ('Versions: ' if en else '版本：')+f"Safetensors {r['versions']['safetensors']}; Torch API {r['versions']['torch']}.",'']
        if r['backend']=='jittor':details += [('Sources: ' if en else '源码：')+f"Jittor `{r['framework_commit']}`; jittor-compat `{r['compat_commit']}`.",'']
        if r['backend']=='jittor' and r.get('compat_commit')==PENDING_COMPAT['commit']:
            details += [('Compat source: pending ' if en else 'compat 来源：待合并的 ')+f"[Jittor/jittor#{PENDING_COMPAT['number']}]({PENDING_COMPAT['url']})"+(' (assumed to merge); pinned to `743419b` until then.' if en else '（假定合并）；在此之前固定为 `743419b`。'),'']
        if r.get('device_name'):details += [('Device: ' if en else '设备：')+str(r['device_name'])+'.','']
        if r['kind']=='official-tests':
            details += [('Selected nodes:' if en else '选定节点：'),'']+['- `'+n+'`' for n in r['nodes']]+['',('Result: ' if en else '结果：')+str(len(r['passed_nodes']))+(' passed; exit code ' if en else ' 项通过；退出码 ')+str(r['exit_code'])+'.','']
            for report in r['reports']:
                if report['outcome']!='passed':details += [f'- `{report["nodeid"]}`: {report["when"]} {report["outcome"]}.']
        else:
            details += [('Selected configuration: ' if en else '选定配置：')+scope(r,en)+'.','',
                        ('Result: ' if en else '结果：')+result_text(r,en),'']
        details += [('Evidence: fixed upstream payload checked before and after execution; '+('zero Jittor fallback.' if r['backend']=='jittor' else 'independent native Torch runtime.') if en else '证据：执行前后校验固定上游完整文件；'+('Jittor fallback 无增加。' if r['backend']=='jittor' else '独立原生 Torch 环境。')),'']
    return '\n'.join(matrix).rstrip()+'\n','\n'.join(details).rstrip()+'\n'

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--write','--update',dest='write',action='store_true');a=p.parse_args();lock,_=check();results=json.loads((ROOT/'support/results.json').read_text());runs=results['runs']
    for r in runs:validate(r,lock)
    for en in [False,True]:
        for name,text in zip(['support','validation'],render(runs,en,results.get('host'))):
            path=ROOT/'docs'/(name+('.en' if en else '')+'.md')
            if a.write:path.write_text(text)
            elif path.read_text()!=text:raise ValueError('generated page stale: '+str(path))
if __name__=='__main__':main()
