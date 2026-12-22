"""Download public demonstrations, render RGB observations, and select source frames."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import h5py
import numpy as np
import torch
from .common import write_json, array_hash

TASK_ENVS = {'lift': 'Lift', 'can': 'PickPlaceCan', 'square': 'NutAssemblySquare'}


def demo_key(name):
    return int(name.rsplit('_', 1)[-1])


def inspect_dataset(path, task=None):
    with h5py.File(path, 'r') as data:
        demos = sorted(data['data'], key=demo_key)
        env = json.loads(data['data'].attrs['env_args'])
        if task and env['env_name'] != TASK_ENVS[task]:
            raise ValueError(f"dataset environment {env['env_name']} does not match {task}")
        for name in demos:
            demo = data['data'][name]
            if demo['obs/agentview_image'].shape[1:] != (84, 84, 3):
                raise ValueError('expected RGB84 HWC observations')
            if demo['actions'].shape[-1] != 7:
                raise ValueError('expected seven-dimensional actions')
            for key, width in [('robot0_eef_pos', 3), ('robot0_eef_quat', 4), ('robot0_gripper_qpos', 2)]:
                if demo[f'obs/{key}'].shape[-1] != width:
                    raise ValueError(f'incompatible proprioception: {key}')
        return {'episodes': len(demos), 'env_name': env['env_name'],
                'env_version': env.get('env_version'), 'image_shape': [84, 84, 3],
                'masks': list(data.get('mask', {}))}


def source_frames(path, filter_key=None, seed=4242):
    """Select step zero from 16 training-mask episodes, in numeric demo order."""
    with h5py.File(path, 'r') as data:
        decode = lambda key: [v.decode() if isinstance(v, bytes) else str(v) for v in data[f'mask/{key}'][:]]
        train, valid = set(decode('train')), set(decode('valid'))
        if not train.isdisjoint(valid):
            raise ValueError('train and validation masks overlap')
        if filter_key is None:
            effective = 'train'
        elif filter_key in data['mask'] and set(decode(filter_key)).issubset(train):
            effective = filter_key
        elif f'{filter_key}_train' in data['mask']:
            effective = f'{filter_key}_train'
        else:
            raise ValueError('checkpoint filter has no training-only source mask')
        names = sorted(decode(effective), key=demo_key)
        if len(names) < 16 or len(names) != len(set(names)) or not set(names).issubset(train):
            raise ValueError('source mask must contain at least 16 distinct training demos')
        chosen = np.random.RandomState(seed).choice(len(names), 16, replace=False)
        selected = [names[int(i)] for i in chosen]
        images = np.stack([data[f'data/{name}/obs/agentview_image'][0] for name in selected])
    if images.dtype != np.uint8 or images.shape != (16, 84, 84, 3):
        raise ValueError('expected uint8 RGB84 demonstration images')
    rgb = torch.from_numpy(images.copy()).permute(0, 3, 1, 2).float().div(255)
    crops = rgb[:, :, 4:80, 4:80].contiguous()
    return crops, {'seed': seed, 'filter': effective, 'demo_names': selected,
                   'step': 0, 'images_sha256': array_hash(crops.numpy())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    download = sub.add_parser('download')
    download.add_argument('--tasks', nargs='+', choices=TASK_ENVS, default=list(TASK_ENVS))
    download.add_argument('--root', default='data/robomimic')
    download.add_argument('--dry-run', action='store_true')
    render = sub.add_parser('render')
    render.add_argument('--dataset', required=True, help='downloaded low_dim_v15.hdf5')
    render.add_argument('--output-name', default='image.hdf5')
    render.add_argument('--n', type=int, help='optional small rendering check')
    inspect = sub.add_parser('inspect')
    inspect.add_argument('--dataset', required=True)
    inspect.add_argument('--task', choices=TASK_ENVS)
    source = sub.add_parser('source')
    source.add_argument('--dataset', required=True)
    source.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    if args.command == 'download':
        cmd = [sys.executable, '-m', 'robomimic.scripts.download_datasets', '--tasks', *args.tasks,
               '--dataset_types', 'ph', '--hdf5_types', 'low_dim', '--download_dir', args.root]
        if args.dry_run:
            cmd.append('--dry_run')
        subprocess.run(cmd, check=True)
    elif args.command == 'render':
        destination = Path(args.dataset).resolve().parent / args.output_name
        if Path(args.output_name).name != args.output_name or destination.exists():
            parser.error('output-name must be a new filename in the dataset directory')
        cmd = [sys.executable, '-m', 'robomimic.scripts.dataset_states_to_obs',
               '--dataset', args.dataset, '--output_name', args.output_name,
               '--camera_names', 'agentview', 'robot0_eye_in_hand', '--camera_height', '84',
               '--camera_width', '84', '--done_mode', '0']
        if args.n is not None:
            cmd += ['--n', str(args.n)]
        subprocess.run(cmd, check=True)
    elif args.command == 'inspect':
        print(json.dumps(inspect_dataset(args.dataset, args.task), indent=2))
    else:
        frames, metadata = source_frames(args.dataset)
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            torch.save(frames, stream)
        write_json(path.with_suffix('.json'), metadata)


if __name__ == '__main__':
    main()
