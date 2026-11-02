"""Generate compact support and readable validation from locked execution records."""
import argparse,json
from upstream_inventory import ROOT,check
from run_upstream_tests import passed_nodes
import framework_identity
TASKS=[('unit-tests','单测','Unit tests','official-tests'),('roundtrip','张量序列化与加载','Tensor serialization and loading','roundtrip')]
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
        if kind=='roundtrip' and any(all(r.get(k)==q.get(k) for k in ['shape','dtype','seed','payload_sha256','payload_bytes']) for q in refs):return 'Verified selected configuration' if en else '选定配置已验证'
        if kind=='official-tests' and r['passed_nodes'] and sorted(r['passed_nodes'])==sorted(r['collected']) and any(r['nodes']==q['nodes'] and r['passed_nodes']==q['passed_nodes'] for q in refs):return 'Selected tests passed' if en else '选定单测通过'
    return 'Unverified' if en else '未验证'

def render(runs,en=False,host=None):
    suffix='.en' if en else '';lang=2 if en else 1
    matrix=['# '+('Support' if en else '支持范围'),'','Unverified means no matching acceptance evidence. Status applies to the selected configuration; other hardware needs independent execution.' if en else '未验证表示缺少匹配的验收证据。状态限定于选定配置；其他芯片独立验收。','',f'[Testing](testing{suffix}.md) · [Validation](validation{suffix}.md)' if en else '[测试方法](testing.md) · [验证记录](validation.md)','','| '+('Task' if en else '任务')+' | CPU | CUDA | ROCm | Ascend |','| --- | --- | --- | --- | --- |']
    details=['# '+('Validation records' if en else '验证记录'),'','[Acceptance criteria](testing.en.md#acceptance)' if en else '[验收标准](testing.md#acceptance)','']
    for task in TASKS:
        ident,name,kind=task[0],task[lang],task[3]
        matrix.append('| '+(f'[{name}](testing{suffix}.md)' if ident=='unit-tests' else name)+' | '+' | '.join(f'[{status(runs,kind,d,en)}](validation{suffix}.md#{ident})' for d in DEVICES)+' |')
        details += [f'<a id="{ident}"></a>',f'## {name}','',('**Devices:** CPU; CUDA/ROCm/Ascend unverified.' if en else '**设备：** CPU；CUDA/ROCm/Ascend 未验证。'),'']
        if ident=='unit-tests' and host:
            details += [('**Host tooling:** ' if en else '**维护工具单测：** ')+str(host['passed'])+(' passed; source integrity, backend identity, phase outcomes and report generation.' if en else ' 项通过；覆盖源码完整性、后端身份、阶段结果与报告生成。'),'']
        chosen=[r for r in runs if r['kind']==kind]
        if not chosen:details += [('**Selected configuration:** no execution record.' if en else '**已选配置：** 暂无执行记录。'),'']
        for r in chosen:
            backend='Jittor' if r['backend']=='jittor' else 'Native PyTorch'
            details += [f'### {backend} / {r["hardware"]} / CPU','',f'**'+('Versions' if en else '版本')+f':** Safetensors {r["versions"]["safetensors"]}; Torch API {r["versions"]["torch"]}.','']
            if r['backend']=='jittor':
                details += [('**Sources:** ' if en else '**源码：** ')+f"Jittor `{r['framework_commit']}`; jittor-compat `{r['compat_commit']}`.",'']
            if kind=='official-tests':
                details += [('**Selected configuration:** ' if en else '**已选配置：** ')+', '.join('`'+n+'`' for n in r['nodes']), '',('**Result:** ' if en else '**结果：** ')+str(len(r['passed_nodes']))+(' passed; exit code ' if en else ' 项通过；退出码 ')+str(r['exit_code'])+'.','']
                for report in r['reports']:
                    if report['outcome']!='passed':details += [f'- `{report["nodeid"]}`: {report["when"]} {report["outcome"]}.']
            else:details += [('**Selected configuration:** ' if en else '**已选配置：** ')+f'{r["dtype"]}, {r["shape"]}, seed {r["seed"]}, warmup {r["warmup"]}, iterations {r["iterations"]}.','',('**Result:** ' if en else '**结果：** ')+f'exit {r["exit_code"]}; '+(f'median {r["median_seconds"]:.6g} s; exact roundtrip.' if r['exit_code']==0 else r.get('error','failed')),'']
            details += [('**Evidence:** fixed upstream payload verified before/after execution; '+('zero Jittor fallback.' if r['backend']=='jittor' else 'independent native Torch runtime.') if en else '**证据：** 执行前后校验固定上游完整文件；'+('Jittor fallback 无增加。' if r['backend']=='jittor' else '独立原生 Torch 环境。')),'']
        details += [('**Uncovered:** other models, dtypes, sizes and devices; distributed storage and production throughput. Serialization has no backward operation.' if en else '**未覆盖：** 其他模型、dtype、规模与设备；分布式存储及生产吞吐。序列化不涉及反向传播。'),'']
    return '\n'.join(matrix)+'\n','\n'.join(details)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--write',action='store_true');a=p.parse_args();lock,_=check();results=json.loads((ROOT/'support/results.json').read_text());runs=results['runs']
    for r in runs:validate(r,lock)
    for en in [False,True]:
        for name,text in zip(['support','validation'],render(runs,en,results.get('host'))):
            path=ROOT/'docs'/(name+('.en' if en else '')+'.md')
            if a.write:path.write_text(text)
            elif path.read_text()!=text:raise ValueError('generated page stale: '+str(path))
if __name__=='__main__':main()
