"""Compare a Jittor checkpoint benchmark against the native PyTorch reference."""
import argparse, json
from pathlib import Path

KEYS = ('kind', 'device', 'model_sha256', 'seed', 'warmup', 'iterations', 'workloads')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jittor', type=Path)
    parser.add_argument('torch', type=Path)
    args = parser.parse_args()
    left = json.loads(args.jittor.read_text())
    right = json.loads(args.torch.read_text())
    for key in KEYS:
        if left.get(key) != right.get(key):
            raise ValueError('incomparable ' + key)
    for value in (left, right):
        if value.get('exit_code') != 0 or not value.get('results'):
            raise ValueError('incomplete measurement: ' + str(value.get('error')))
    a = {row['workload']: row for row in left['results']}
    b = {row['workload']: row for row in right['results']}
    if set(a) != set(b):
        raise ValueError('workload sets differ')
    table = {}
    for workload in a:
        jittor, torch = a[workload], b[workload]
        table[workload] = {
            'jittor_median_seconds': jittor['median_seconds'],
            'torch_median_seconds': torch['median_seconds'],
            'jittor_cold_seconds': jittor['cold_seconds'],
            'torch_cold_seconds': torch['cold_seconds'],
            'jittor_mb_s': jittor.get('median_mb_s'),
            'torch_mb_s': torch.get('median_mb_s'),
            'jittor_over_torch': jittor['median_seconds'] / torch['median_seconds'],
            'jittor_cold_over_torch': jittor['cold_seconds'] / torch['cold_seconds'],
        }
    print(json.dumps({'device': left['device'], 'model_sha256': left['model_sha256'],
                      'ratio_definition': 'jittor_over_torch = jittor median / torch median; '
                                          'greater than 1 means Jittor is slower',
                      'workloads': table}, indent=2))


if __name__ == '__main__':
    main()
