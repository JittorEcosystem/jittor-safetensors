"""Measure real-checkpoint Safetensors I/O for the Jittor shim and native PyTorch.

The same checkpoint file, dtype and device are used on both backends.  Every
workload runs once untimed-before-warmup for a separate cold-start figure, then
warmup and repeated measured iterations; median and p90 are reported over the
measured samples.  Workloads:

``load_full``    ``load_file(model, device=...)`` for the whole checkpoint
``load_touch``   ``load_file`` plus a reduction over every tensor, so a
                 zero-copy loader is charged for actually reading the data
``save_bytes``   ``save({name: tensor})`` from a device-resident state dict
``save_file``    ``save_file(...)`` from a device-resident state dict
``slice_read``   ``safe_open`` + ``get_slice`` row slices of selected tensors
``metadata``     ``safe_open`` + ``get_slice(...).get_shape()`` for every tensor

Values are checked byte-for-byte against the checkpoint payload for a
deterministic sample of tensors, so a fast-but-wrong conversion cannot pass.
"""
import argparse, hashlib, json, math, os, platform, statistics, struct, time
from pathlib import Path
from _runtime import outside_output, runtime_context

WORKLOADS = ('load_full', 'load_touch', 'save_bytes', 'save_file', 'slice_read', 'metadata')


def sync(torch, jt):
    if jt is not None:
        jt.sync_all()
    elif torch.cuda.is_available():
        torch.cuda.synchronize()


def p90(values):
    if len(values) < 2:
        return values[0]
    return statistics.quantiles(values, n=10, method='inclusive')[8]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def header(path):
    with open(path, 'rb') as stream:
        size = struct.unpack('<Q', stream.read(8))[0]
        return json.loads(stream.read(size)), 8 + size


def raw(tensor):
    """Exact bytes; NumPy has no bfloat16 so reinterpret it first."""
    import torch as backend
    tensor = tensor.cpu().contiguous()
    if tensor.dtype == backend.bfloat16:
        tensor = tensor.view(backend.int16)
    return tensor.numpy().tobytes()


def sample_names(names, header_map, budget=64 << 20, limit=8):
    """Deterministically pick whole tensors that fit a byte budget."""
    chosen, total = [], 0
    for name in sorted(names):
        length = header_map[name]['data_offsets'][1] - header_map[name]['data_offsets'][0]
        if length and total + length <= budget:
            chosen.append(name)
            total += length
        if len(chosen) >= limit:
            break
    return chosen


def file_bytes(path, header_map, base, name, length=None):
    start, stop = header_map[name]['data_offsets']
    if length is not None:
        stop = start + length
    with open(path, 'rb') as stream:
        stream.seek(base + start)
        return stream.read(stop - start)


def measure(step, check, torch, jt, warmup, iterations):
    sync(torch, jt)
    start = time.perf_counter()
    value = step()
    sync(torch, jt)
    cold = time.perf_counter() - start
    check(value)
    del value
    sync(torch, jt)
    for _ in range(warmup):
        step()
        sync(torch, jt)
    samples = []
    for _ in range(iterations):
        sync(torch, jt)
        start = time.perf_counter()
        step()
        sync(torch, jt)
        samples.append(time.perf_counter() - start)
    return cold, samples


def run_workload(name, args, torch, jt, model, header_map, base, tensors):
    from safetensors import safe_open
    from safetensors.torch import load, load_file, save, save_file

    names = sorted(k for k in header_map if k != '__metadata__')
    total_bytes = sum(v['data_offsets'][1] - v['data_offsets'][0] for k, v in header_map.items() if k != '__metadata__')
    verify = sample_names(names, header_map)
    record = dict(workload=name, tensors=len(names), payload_bytes=total_bytes,
                  verify_tensors=verify)

    def same_as_file(value, keys):
        for key in keys:
            if raw(value[key]) != file_bytes(model, header_map, base, key):
                raise RuntimeError('tensor bytes differ from checkpoint: ' + key)

    if name == 'load_full':
        step = lambda: load_file(model, device=args.device)
        check = lambda value: same_as_file(value, verify)
        record['assertions'] = ['tensor count', 'sampled bytes exact', 'device']
        record['device'] = args.device
    elif name == 'load_touch':
        def step():
            loaded = load_file(model, device=args.device)
            total = None
            for tensor in loaded.values():
                part = tensor.sum()
                total = part if total is None else total + part
            return loaded, total
        def check(value):
            loaded, total = value
            same_as_file(loaded, verify)
            if not math.isfinite(float(total.item())):
                raise RuntimeError('non-finite sum over loaded tensors')
        record['assertions'] = ['sampled bytes exact', 'every tensor read by a reduction']
        record['device'] = args.device
    elif name == 'save_bytes':
        if tensors is None:
            tensors = load_file(model, device=args.device)
            sync(torch, jt)
        step = lambda: save(tensors)
        def check(payload):
            decoded = load(payload)
            if sorted(decoded) != names:
                raise RuntimeError('decoded tensor names differ')
            for key in verify:
                if raw(decoded[key]) != raw(tensors[key]):
                    raise RuntimeError('saved tensor bytes differ: ' + key)
            record['payload_sha256'] = hashlib.sha256(payload).hexdigest()
            del decoded
        record['assertions'] = ['decoded names', 'sampled bytes exact after save']
    elif name == 'save_file':
        if tensors is None:
            tensors = load_file(model, device=args.device)
            sync(torch, jt)
        if not args.scratch_dir:
            raise ValueError('save_file needs --scratch-dir')
        target = Path(args.scratch_dir) / (args.backend + '-' + args.device + '.safetensors')
        target.parent.mkdir(parents=True, exist_ok=True)
        step = lambda: save_file(tensors, target)
        def check(_):
            saved, saved_base = header(target)
            saved_names = sorted(k for k in saved if k != '__metadata__')
            if saved_names != names:
                raise RuntimeError('saved tensor names differ')
            for key in verify:
                if file_bytes(target, saved, saved_base, key) != raw(tensors[key]):
                    raise RuntimeError('saved file bytes differ: ' + key)
            record['payload_sha256'] = sha256_file(target)
            record['path'] = str(target)
        record['assertions'] = ['tensor names', 'sampled file bytes exact']
    elif name == 'slice_read':
        picked = [k for k in names if header_map[k]['shape']
                  and header_map[k]['data_offsets'][1] > header_map[k]['data_offsets'][0]][:args.slice_tensors]
        if not picked:
            raise ValueError('no tensor has a leading dimension to slice')
        rows = args.slice_rows
        def step():
            with safe_open(model, framework='pt', device=args.device) as handle:
                return [handle.get_slice(key)[:rows] for key in picked]
        def check(values):
            fetched = 0
            for key, tensor in zip(picked, values):
                row_bytes = ((header_map[key]['data_offsets'][1] - header_map[key]['data_offsets'][0])
                             // max(1, header_map[key]['shape'][0]))
                length = min(rows, header_map[key]['shape'][0]) * row_bytes
                fetched += length
                if raw(tensor) != file_bytes(model, header_map, base, key, length):
                    raise RuntimeError('sliced bytes differ: ' + key)
            record['fetched_bytes'] = fetched
        record['slice_tensors'] = len(picked)
        record['slice_rows'] = rows
        record['assertions'] = ['sampled slice bytes exact', 'device']
        record['payload_bytes'] = None
    elif name == 'metadata':
        def step():
            with safe_open(model, framework='pt', device=args.device) as handle:
                return [handle.get_slice(key).get_shape() for key in names]
        def check(shapes):
            if len(shapes) != len(names) or any(list(s) != header_map[k]['shape'] for s, k in zip(shapes, names)):
                raise RuntimeError('metadata shapes differ from header')
        record['assertions'] = ['every tensor descriptor matches header']
        record['payload_bytes'] = None
    else:
        raise ValueError('unknown workload ' + name)

    cold, seconds = measure(step, check, torch, jt, args.warmup, args.iterations)
    median = statistics.median(seconds)
    record.update(cold_seconds=cold, warmup=args.warmup, iterations=args.iterations,
                  seconds=seconds, median_seconds=median, p90_seconds=p90(seconds))
    if record.get('payload_bytes') is None:
        record['payload_bytes'] = record.get('fetched_bytes', 0)
    if record['payload_bytes']:
        record['median_mb_s'] = record['payload_bytes'] / 1e6 / median
        record['cold_mb_s'] = record['payload_bytes'] / 1e6 / cold
    items = len(picked) if name == 'slice_read' else len(names)
    record['median_items_s'] = items / median
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--backend', required=True, choices=['jittor', 'torch'])
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--model', required=True)
    parser.add_argument('--workloads', default='load_full,load_touch,save_bytes,slice_read,metadata')
    parser.add_argument('--scratch-dir')
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--iterations', type=int, default=5)
    parser.add_argument('--verify-tensors', type=int, default=8)
    parser.add_argument('--slice-tensors', type=int, default=16)
    parser.add_argument('--slice-rows', type=int, default=128)
    parser.add_argument('--candidate-overlay')
    parser.add_argument('--evidence', required=True)
    args = parser.parse_args()
    if min(args.iterations, args.verify_tensors, args.slice_tensors, args.slice_rows) < 1 or args.warmup < 0:
        parser.error('positive counts and nonnegative warmup required')
    workloads = [item.strip() for item in args.workloads.split(',') if item.strip()]
    if not workloads or set(workloads) - set(WORKLOADS):
        parser.error('unknown workload in ' + args.workloads)
    if args.candidate_overlay and args.backend != 'jittor':
        parser.error('--candidate-overlay applies to the Jittor backend only')
    output = outside_output(args.evidence)
    model = str(Path(args.model).expanduser().resolve())
    record = dict(kind='safetensors-checkpoint-benchmark', backend=args.backend,
                  device=args.device, model=model, workloads=workloads,
                  seed=0, tf32='disabled', jittor_math='strict',
                  python=platform.python_version(),
                  threads={name: os.environ.get(name) for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')})
    code = 1
    try:
        header_map, base = header(model)
        record.update(model_bytes=Path(model).stat().st_size,
                      model_sha256=sha256_file(model))
        with runtime_context(args.backend, args.device, args.candidate_overlay) as (torch, jt, identity):
            record.update(identity)
            if args.device == 'cuda':
                record['device_name'] = torch.cuda.get_device_name(0)
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            except (AttributeError, RuntimeError):
                pass
            tensors = None
            if {'save_bytes', 'save_file'} & set(workloads):
                from safetensors.torch import load_file
                tensors = load_file(model, device=args.device)
                sync(torch, jt)
            rows = [run_workload(name, args, torch, jt, model, header_map, base, tensors)
                    for name in workloads]
            del tensors
            sync(torch, jt)
            record['results'] = rows
            record['fallback_after'] = int(jt.core.backend_fallback_count()) if jt else None
        record.update(exit_code=0)
        code = 0
    except Exception as error:
        record['error'] = type(error).__name__ + ': ' + str(error)
    record['exit_code'] = code
    with output.open('x') as stream:
        json.dump(record, stream, indent=2)
        stream.write('\n')
    print(json.dumps(record, indent=2))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
