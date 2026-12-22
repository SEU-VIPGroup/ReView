"""ACT on robomimic Lift, Can and Square: training and paired camera evaluation.

    python -m review.robomimic.act train --task can --dataset data/robomimic/can/ph/image.hdf5 \\
        --output runs/act_can
    python -m review.robomimic.act evaluate --task can --dataset data/robomimic/can/ph/image.hdf5 \\
        --checkpoint runs/act_can/step_0030000.pt --level L2 --camera-seed 110 --output outputs/act_can_L2_c110

The policy receives one RGB frame and the end-effector pose with the gripper joints. It is
trained on the 180 demonstrations of ``mask/train`` and validated on the 20 of
``mask/valid``. Select checkpoints with ``evaluate --level nominal`` on development seeds.
"""
import argparse
import copy
import json
import random
import time

import h5py
import numpy as np
import torch

from review import (FixedHomography, GeometryBinding, build_reference, fit_initial_spatial,
                    full84_to_crop_sampler, warp_distance_px)
from review.baselines import (actmad_step, adapt_batchnorm, batchnorm_layers, fit_ecc, fit_sift,
                              normalization_layers)
from review.drift import LEVELS, sample_drift
from review.features import ACTLayer1Features, ImageNetLayer1Features
from review.initial_spatial import _geometry
from review.pixel import fit_images
from review.policies.act import ACTConfig, ACTPolicy
from .common import configure_runtime, new_directory, write_json
from .data import TASK_ENVS, demo_key, source_frames
from .sim import Episode, reset_images, seed_everything

STATE_KEYS = ('robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos')
EVAL_SEED_BASE, EPISODES, HORIZON = 73300, 25, 300
TARGET_SEEDS = (62401, 62402, 62403, 62404)
# The paper's robomimic ACT cells use these camera draws; every other block uses 15-19.
CAMERA_SEEDS = (110, 111, 112, 113, 114)
METHODS = ('no_adapt', 'review', 'review-pix', 'review-imagenet', 'ecc', 'sift', 'oracle', 'actmad', 'adabn')


class RobomimicACT:
    """Policy weights with the training-set statistics of state and action."""

    def __init__(self, policy, statistics, device):
        self.policy, self.device = policy.to(device).eval(), device
        self.statistics = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in statistics.items()}

    @classmethod
    def load(cls, checkpoint, device='cuda:0'):
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
        policy = ACTPolicy(ACTConfig(**payload['config']))
        policy.load_state_dict(payload['model'])
        policy.float().requires_grad_(False)
        return cls(policy, payload['statistics'], device), payload

    @torch.inference_mode()
    def act(self, image, state, grid=None, binding=None):
        """uint8 84,84,3 image and nine-dimensional state -> eight executed actions."""
        rgb = torch.from_numpy(image.copy()).permute(2, 0, 1).float().div(255)[None].to(self.device)
        crop = (rgb[..., 4:80, 4:80].contiguous() if grid is None
                else full84_to_crop_sampler(rgb, grid, binding))
        s = self.statistics
        state = (torch.from_numpy(state) - s['state_mean']) / s['state_std']
        chunk = self.policy(crop, state[None].to(self.device))[0, :self.policy.config.action_horizon]
        return (chunk.float().cpu() * s['action_std'] + s['action_mean']).numpy()


def _split(stream, name):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in stream[f'mask/{name}'][:]]


def _load(dataset, split):
    demos = []
    with h5py.File(dataset, 'r') as stream:
        for name in sorted(_split(stream, split), key=demo_key):
            group = stream[f'data/{name}']
            state = np.concatenate([group[f'obs/{key}'][:] for key in STATE_KEYS], 1)
            demos.append((group['obs/agentview_image'][:], state.astype(np.float32),
                          group['actions'][:].astype(np.float32)))
    return demos


class Chunks:
    """Frame, state and the next sixteen actions, held on the GPU."""

    def __init__(self, demos, statistics, chunk, device):
        frames, states, actions, index, padded = [], [], [], [], []
        offset = 0
        for rgb, state, action in demos:
            length = len(action)
            steps = np.arange(length)[:, None] + np.arange(chunk)
            index.append(offset + np.clip(steps, 0, length - 1))
            padded.append(steps >= length)
            frames.append(rgb)
            states.append((state - statistics['state_mean']) / statistics['state_std'])
            actions.append((action - statistics['action_mean']) / statistics['action_std'])
            offset += length
        put = lambda x: torch.from_numpy(np.concatenate(x)).to(device)  # noqa: E731
        self.frames = put(frames).permute(0, 3, 1, 2).contiguous()
        self.states, self.actions = put(states).float(), put(actions).float()
        self.index, self.padded = put(index), put(padded)

    def __len__(self):
        return len(self.index)

    def batch(self, index, random_crop):
        rgb = self.frames[index].float().div(255)
        if random_crop:
            top, left = torch.randint(0, 9, (2, len(index)), device=rgb.device)
        else:
            top = left = torch.full((len(index),), 4, device=rgb.device)
        span = torch.arange(76, device=rgb.device)
        rows = (top[:, None] + span)[:, None, :, None].expand(-1, 3, -1, 84)
        columns = (left[:, None] + span)[:, None, None, :].expand(-1, 3, 76, -1)
        padded = self.padded[index]
        actions = self.actions[self.index[index]] * (~padded).unsqueeze(-1)
        return rgb.gather(2, rows).gather(3, columns), self.states[index], actions, padded


def train(args):
    configure_runtime()
    output = new_directory(args.output)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    demos = _load(args.dataset, 'train')
    statistics = {}
    for name, column in (('state', 1), ('action', 2)):
        values = np.concatenate([demo[column] for demo in demos]).astype(np.float64)
        statistics[f'{name}_mean'] = values.mean(0).astype(np.float32)
        statistics[f'{name}_std'] = np.maximum(values.std(0), 1e-6).astype(np.float32)
    config, device = ACTConfig(), args.device
    data = Chunks(demos, statistics, config.chunk_size, device)
    held_out = Chunks(_load(args.dataset, 'valid'), statistics, config.chunk_size, device)
    policy = ACTPolicy(config).to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4, weight_decay=1e-4)
    best, step, started = float('inf'), 0, time.time()
    while step < args.steps:
        order = torch.randperm(len(data), device=device)
        for index in order[:len(order) // args.batch_size * args.batch_size].split(args.batch_size):
            policy.train()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                losses = policy(*data.batch(index, random_crop=True))
            optimizer.zero_grad(set_to_none=True)
            losses['loss'].backward()
            norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            if not bool(torch.isfinite(losses['loss'])) or not bool(torch.isfinite(norm)):
                raise FloatingPointError(f'non-finite loss or gradient at step {step + 1}')
            optimizer.step()
            step += 1
            if step % 500 == 0 or step == args.steps:
                policy.eval()
                total = count = 0.
                with torch.no_grad():
                    for part in torch.arange(len(held_out), device=device).split(256):
                        image, state, actions, padded = held_out.batch(part, random_crop=False)
                        valid = (~padded).unsqueeze(-1).expand_as(actions)
                        total += float(((policy(image, state) - actions).abs() * valid).sum())
                        count += float(valid.sum())
                record = {'step': step, 'loss': float(losses['loss']), 'l1': float(losses['l1']),
                          'kl': float(losses['kl']), 'val_l1': total / count,
                          'elapsed_s': time.time() - started}
                with (output / 'metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(record) + '\n')
                print(json.dumps(record), flush=True)
                payload = {'policy': 'act', 'task': args.task, 'step': step, 'model': policy.state_dict(),
                           'config': config.as_dict(), 'statistics': statistics, 'val_l1': total / count}
                torch.save(payload, output / 'last.pt')
                if total / count < best:
                    best = total / count
                    torch.save(payload, output / 'best_val.pt')
                if step % 5000 == 0:
                    torch.save(payload, output / f'step_{step:07d}.pt')
            if step >= args.steps:
                break


def calibrate(method, act, source, target, binding, homography, args):
    """Return (deployed policy, warp or None, record)."""
    policy, device = act.policy, act.device
    if method == 'no_adapt':
        return act, None, {}
    if method in ('actmad', 'adabn'):
        adapted = copy.deepcopy(policy)
        module = adapted.model.backbone.resnet
        crops = target[..., 4:80, 4:80].contiguous().to(device)
        if method == 'actmad':
            record = actmad_step(module, adapted.encode_image, normalization_layers(module),
                                 source.to(device), crops)
        else:
            record = {'layers': adapt_batchnorm(adapted.encode_image, batchnorm_layers(module), crops)}
        adapted.eval().requires_grad_(False)
        return RobomimicACT(adapted, act.statistics, device), None, record
    if method in ('ecc', 'sift'):
        warp, record = (fit_ecc if method == 'ecc' else fit_sift)(source, target, device)
        return act, warp, record
    if method == 'oracle':
        warp, record = FixedHomography(homography, device), {}
        geometry = _geometry(warp, binding)
    elif method == 'review-pix':
        warp, details, geometry, _ = fit_images(source, target, binding.sensor_focal, device)
        record = {'final_objective': details['final']}
    else:
        features = (ImageNetLayer1Features(args.imagenet_weights) if method == 'review-imagenet'
                    else ACTLayer1Features(policy)).to(device).eval()
        reference = build_reference(features, source.to(device), geometry=binding,
                                    source_id='demo16', model_id=method)
        result = fit_initial_spatial(features, reference, target.to(device), model_id=method)
        warp, geometry, record = result.warp, result.geometry, {'final_objective': result.losses['final']}
    if method != 'oracle':
        record['theta'] = [*warp.W.tolist(), *warp.U.tolist()]
    return act, (warp if geometry['valid'] else None), {**record, 'geometry': geometry}


def rollout(act, args, seed, drift, warp, binding):
    episode = Episode(args.dataset, args.task, seed, drift)
    try:
        grid = None if warp is None else warp.grid((1, 1, 76, 76)).detach()
        initial, steps, success = episode.state_sha256, 0, False
        while steps < args.horizon and not success:
            for action in act.act(episode.image, episode.state(STATE_KEYS), grid, binding):
                success = episode.step(action)
                steps += 1
                if success or steps >= args.horizon:
                    break
        return {'seed': seed, 'success': success, 'steps': steps, 'state_sha256': initial}
    finally:
        episode.close()


def evaluate(args):
    configure_runtime()
    act, payload = RobomimicACT.load(args.checkpoint, args.device)
    if payload['task'] != args.task:
        raise ValueError('checkpoint belongs to a different task')
    output = new_directory(args.output)
    result = {'task': args.task, 'policy': 'act', 'level': args.level, 'episodes': args.episodes,
              'eval_seed_base': args.eval_seed_base, 'horizon': args.horizon, 'methods': {}}
    drift = source = target = binding = homography = None
    methods = args.methods
    if args.level == 'nominal':
        methods = ['no_adapt']
    else:
        drift = sample_drift(args.level, args.camera_seed)
        source, metadata = source_frames(args.dataset)
        target, focal, homography = reset_images(args.dataset, args.task, drift, TARGET_SEEDS)
        binding = GeometryBinding(focal)
        result.update(camera_seed=args.camera_seed, drift=drift.as_dict(), source=metadata)
        torch.save({'source': source, 'target': target}, output / 'calibration_images.pt')
    for method in methods:
        seed_everything(4242)
        deployed, warp, record = calibrate(method, act, source, target, binding, homography, args)
        if drift is not None:
            record['unadapted'] = warp is None and method not in ('actmad', 'adabn')
            record['table_plane_error_px'] = warp_distance_px(
                torch.eye(3) if warp is None else warp.homography().detach(), torch.as_tensor(homography))
        record['rollouts'] = [rollout(deployed, args, args.eval_seed_base + i, drift, warp, binding)
                              for i in range(args.episodes)]
        record['successes'] = sum(row['success'] for row in record['rollouts'])
        result['methods'][method] = record
        write_json(output / 'results.json', result)
        print(f"{args.task} {args.level} camera={args.camera_seed} {method} "
              f"{record['successes']}/{args.episodes}", flush=True)
    states = {tuple(r['state_sha256'] for r in m['rollouts']) for m in result['methods'].values()}
    if len(states) != 1:
        raise RuntimeError('methods were evaluated from different initial states')
    result['complete'] = True
    write_json(output / 'results.json', result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('train', 'evaluate'):
        command = commands.add_parser(name)
        command.add_argument('--task', choices=TASK_ENVS, required=True)
        command.add_argument('--dataset', required=True)
        command.add_argument('--output', required=True)
        command.add_argument('--device', default='cuda:0')
        if name == 'train':
            command.add_argument('--steps', type=int, default=30000)
            command.add_argument('--batch-size', type=int, default=128)
            command.add_argument('--seed', type=int, default=20260914)
        else:
            command.add_argument('--checkpoint', required=True)
            command.add_argument('--level', choices=('nominal', *LEVELS), required=True)
            command.add_argument('--camera-seed', type=int, default=CAMERA_SEEDS[0])
            command.add_argument('--methods', nargs='+', choices=METHODS,
                                 default=['no_adapt', 'actmad', 'ecc', 'oracle', 'review-pix', 'review'])
            command.add_argument('--imagenet-weights', help='local torchvision resnet18 state dict')
            command.add_argument('--episodes', type=int, default=EPISODES)
            command.add_argument('--eval-seed-base', type=int, default=EVAL_SEED_BASE)
            command.add_argument('--horizon', type=int, default=HORIZON)
    args = parser.parse_args(argv)
    (train if args.command == 'train' else evaluate)(args)


if __name__ == '__main__':
    main()
