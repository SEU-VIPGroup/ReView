"""Summarize newly generated paired rollouts; no stored paper results required."""
import argparse
import csv
import io
import json
from pathlib import Path
import numpy as np
from .benchmark import validate_pairing


def _number(value):
    return '' if np.isnan(value) else float(value)


def summarize(root):
    groups = {}
    seen = set()
    signatures = {}
    for path in sorted(Path(root).rglob('run.json')):
        run = json.loads(path.read_text())
        if run.get('schema') != 'review.robomimic.run.v1' or run.get('status') != 'complete':
            continue
        identity = (run['task'], run['level'], run['camera_seed'])
        if identity in seen:
            raise ValueError(f'duplicate condition: {identity}')
        seen.add(identity)
        signature = (run['checkpoint_sha256'], run['horizon'], run['episodes'], run['fit_steps'],
                     run['eval_seed_base'], run.get('identity_check', False))
        old = signatures.setdefault(run['task'], signature)
        if old != signature:
            raise ValueError('mixed checkpoints or evaluation protocols within one task')
        records = json.loads((path.parent/'episodes.json').read_text())
        validate_pairing(records)
        expected = {(m, e) for m in run['methods'] for e in range(run['episodes'])}
        actual = [(r['method'], r['episode']) for r in records]
        if len(actual) != len(set(actual)) or set(actual) != expected:
            raise ValueError(f'incomplete or duplicated episodes: {path}')
        baseline = [r['success'] for r in records if r['method'] == 'no_adapt']
        baseline = np.mean(baseline) if baseline else np.nan  # no gain without the reference arm
        for method in run['methods']:
            sr = np.mean([r['success'] for r in records if r['method'] == method])
            key = (run['task'], run['level'], method)
            groups.setdefault(key, []).append((sr, sr - baseline, run['camera_seed']))
    rows = []
    for (task, level, method), values in sorted(groups.items()):
        sr = np.asarray([v[0] for v in values]) * 100
        rows.append({'task': task, 'level': level, 'method': method, 'cameras': len(values),
                     'mean_success_percent': float(sr.mean()),
                     'camera_std_percent': float(sr.std(ddof=1)) if len(sr)>1 else '',
                     'paired_gain_points': _number(np.mean([v[1] for v in values]) * 100),
                     'complete_five_camera_set': sorted(v[2] for v in values) == list(range(15,20))})
    # Main aggregate: average levels within each camera, then summarize cameras.
    for task, method in sorted({(task, method) for task, _, method in groups}):
        per_camera = {}
        for (group_task, level, group_method), values in groups.items():
            if group_task == task and group_method == method and level in ('L0','L1','L2','L3'):
                for sr, gain, camera in values:
                    per_camera.setdefault(camera, {})[level] = (sr, gain)
        if per_camera and all(set(levels) == {'L0','L1','L2','L3'} for levels in per_camera.values()):
            values = np.asarray([np.mean(list(levels.values()), axis=0) for levels in per_camera.values()]) * 100
            rows.append({'task': task, 'level': 'all', 'method': method, 'cameras': len(values),
                         'mean_success_percent': float(values[:,0].mean()),
                         'camera_std_percent': float(values[:,0].std(ddof=1)) if len(values)>1 else '',
                         'paired_gain_points': _number(values[:,1].mean()),
                         'complete_five_camera_set': sorted(per_camera) == list(range(15,20))})
    if not rows:
        raise ValueError('no completed runs found')
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--output', help='optional new CSV; otherwise print to stdout')
    args = parser.parse_args(argv)
    rows = summarize(args.root)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as handle:
            handle.write(stream.getvalue())
    else:
        print(stream.getvalue(), end='')


if __name__ == '__main__':
    main()
