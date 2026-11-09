"""Execute one source-locked Safetensors tutorial workflow and record evidence."""
import argparse
import importlib.util
import json
import os
import tempfile
from pathlib import Path

from _runtime import outside_output, runtime_context, torch_device
from upstream_inventory import ROOT

def examples():
    """Discover runnable tutorials so a repository state only offers what it has."""
    return {path.parent.name: path for path in sorted((ROOT / 'examples').glob('*/run.py'))}

MODEL_TASKS = {'metadata', 'conversion', 'loading-benchmark'}


def load_workflow(task):
    path = examples().get(task)
    if path is None:
        raise FileNotFoundError('no tutorial workflow registered for ' + task)
    if not path.is_file():
        raise FileNotFoundError('missing tutorial workflow: ' + str(path))
    name = 'safetensors_workflow_' + task.replace('-', '_')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, 'workflow'):
        raise TypeError(path.name + ' does not expose workflow()')
    return module.workflow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, choices=sorted(examples()))
    parser.add_argument('--backend', required=True, choices=['jittor', 'torch'])
    parser.add_argument('--device', choices=['cpu', 'cuda', 'ascend'], default='cpu')
    parser.add_argument('--evidence', required=True)
    parser.add_argument('--model', help='source-locked checkpoint for metadata/conversion/loading-benchmark')
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--iterations', type=int, default=5)
    args = parser.parse_args()
    if args.iterations < 1 or args.warmup < 0:
        parser.error('positive iterations and nonnegative warmup required')
    if args.task in MODEL_TASKS and not args.model:
        parser.error('--model is required for ' + args.task)
    model = Path(args.model).expanduser().resolve() if args.model else None
    if model is not None and not model.is_file():
        parser.error('checkpoint does not exist: ' + str(model))
    output = outside_output(args.evidence)
    workdir = Path(tempfile.mkdtemp(
        prefix='safetensors-' + args.task + '-', dir=os.environ.get('TMPDIR')))
    record = dict(kind=args.task, backend=args.backend, device=args.device,
                  warmup=args.warmup, iterations=args.iterations)
    code = 1
    identity = {}
    try:
        workflow = load_workflow(args.task)
        with runtime_context(args.backend, args.device) as (torch, jt, live_identity):
            identity = live_identity
            record.update(identity)
            physical = torch_device(args.device)
            result = workflow(torch=torch, jt=jt, device=physical, workdir=workdir,
                              model=model, warmup=args.warmup, iterations=args.iterations)
            placement = result.get('placement')
            if isinstance(placement, dict) and physical != args.device:
                result['placement'] = {key: args.device if value == physical else value
                                       for key, value in placement.items()}
            record.update(result)
            if result.get('ok') is not True:
                raise RuntimeError('tutorial workflow assertions failed')
        code = 0
    except Exception as error:
        record['error'] = type(error).__name__ + ': ' + str(error)
    finally:
        record.update(identity)
        record['exit_code'] = code
        with output.open('x') as handle:
            json.dump(record, handle, indent=2)
            handle.write('\n')
    print(json.dumps({key: record.get(key) for key in
                      ('kind', 'backend', 'device', 'exit_code', 'error')}, indent=2))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
