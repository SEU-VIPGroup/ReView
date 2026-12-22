"""Source16 -> reset4 -> fit -> paired DP rollouts for one camera condition."""
import argparse
import json
import time
import torch
from review import (FixedHomography, FullFrameCropWarpHandle, GeometryBinding, InitialSpatialConfig,
                    build_reference, check_identity, fit_initial_spatial, save_warp, warp_distance_px)
from review.baselines import actmad_step, adapt_batchnorm, batchnorm_layers, fit_ecc, fit_sift, normalization_layers
from review.features import ImageNetLayer1Features, PooledFeatures, RGBFeatures
from review.initial_spatial import _geometry
from review.pixel import fit_images, GrayVarianceError
from .common import configure_runtime, file_hash, new_directory, write_json
from .data import source_frames, inspect_dataset
from .drift import sample_drift, LEVELS

METHODS = ('no_adapt', 'review', 'review-pix', 'review-imagenet', 'rgb', 'pooled', 'ecc', 'sift',
           'oracle', 'actmad', 'adabn')
FEATURE_METHODS = ('review', 'review-imagenet', 'rgb', 'pooled')
# Numerical fitting failures count as calibration failures; other errors propagate.
FIT_FAILURES = ('non-finite translation-grid objective', 'non-finite fitting objective')


class Calibrator:
    """Fit every method from the same 16 source crops and four displaced reset frames."""

    def __init__(self, runner, source, target, binding, args, source_id, model_id):
        self.runner, self.source, self.target, self.binding = runner, source, target, binding
        self.args, self.source_id, self.model_id = args, source_id, model_id

    def _features(self, method):
        if method == 'review':
            return self.runner.features
        if method == 'pooled':
            return PooledFeatures(self.runner.features).to(self.args.device)
        features = RGBFeatures((19, 19)) if method == 'rgb' else ImageNetLayer1Features(self.args.imagenet_weights)
        return features.to(self.args.device).eval()

    def _fit(self, method, source, target):
        if method == 'review-pix':
            warp, details, geometry, _ = fit_images(source, target, self.runner.focal, self.args.device)
            return warp, geometry, details['final']
        features = self._features(method)
        reference = build_reference(features, source, geometry=self.binding,
                                    source_id=self.source_id, model_id=self.model_id)
        fitted = fit_initial_spatial(features, reference, target, model_id=self.model_id,
                                     config=InitialSpatialConfig(steps=self.args.steps))
        return fitted.warp, fitted.geometry, fitted.losses['final']

    def __call__(self, method, output, homography):
        """Return (warp or None, calibration record)."""
        if method == 'oracle':
            warp = FixedHomography(homography, self.args.device)
            geometry = _geometry(warp, self.binding)
            return (warp if geometry['valid'] else None), {'geometry': geometry, 'fallback': not geometry['valid']}
        if method in ('ecc', 'sift'):
            warp, record = (fit_ecc if method == 'ecc' else fit_sift)(self.source, self.target, self.args.device)
            return warp, {**record, 'fallback': warp is None}
        try:
            warp, geometry, final = self._fit(method, self.source, self.target)
        except (GrayVarianceError, RuntimeError) as error:
            if not isinstance(error, GrayVarianceError) and str(error) not in FIT_FAILURES:
                raise
            return None, {'fallback': True, 'reason': str(error)}
        record = {'geometry': geometry, 'fallback': not geometry['valid'], 'final_objective': final,
                  'theta': [*warp.W.tolist(), *warp.U.tolist()]}
        save_warp(output / f'{method}.pt', warp, self.binding)
        if not geometry['valid']:
            return None, record
        if self.args.identity_check:
            check = check_identity(lambda a, b: self._fit(method, a, b)[0], self.source, self.target, warp=warp)
            record.update(displacement_px=check.displacement_px, noise_px=check.noise_px,
                          kept_identity=check.keep_identity)
            if check.keep_identity:
                return None, record
        return warp, record


def adapt_encoder(method, runner, source, target):
    """ActMAD or AdaBN on the deployed image encoder; returns a restore function and record."""
    encoder = runner.image_module
    original = {name: value.detach().clone() for name, value in encoder.state_dict().items()}
    source, crops = source.to(runner.device), target[..., 4:80, 4:80].contiguous().to(runner.device)
    if method == 'actmad':
        record = actmad_step(encoder.backbone, encoder.backbone, normalization_layers(encoder), source, crops)
    else:
        layers = batchnorm_layers(encoder)
        if not layers:
            raise ValueError('AdaBN needs BatchNorm layers; the robomimic DP encoder uses GroupNorm')
        record = {'layers': adapt_batchnorm(encoder.backbone, layers, crops)}
    encoder.eval().requires_grad_(False)

    def restore():
        encoder.load_state_dict(original)
        encoder.eval().requires_grad_(False)
    return restore, record


def validate_pairing(records):
    baseline = {r['episode']: r for r in records if r['method'] == 'no_adapt'}
    for row in records:
        paired = baseline[row['episode']]
        for key in ('state_sha256', 'image_sha256', 'numpy_seed', 'policy_seed'):
            if row[key] != paired[key]:
                raise RuntimeError(f"paired evaluation mismatch: {key} for episode {row['episode']}")


def run(args):
    from .render_lifecycle import repaired_render_lifecycle
    from .runner import DPRunner
    configure_runtime()
    if args.episodes < 1 or args.horizon < 1 or args.steps < 0:
        raise ValueError('episodes/horizon must be positive and steps nonnegative')
    if args.eval_seed_base <= 62004 and args.eval_seed_base + args.episodes > 62001:
        raise ValueError('evaluation and target reset seeds overlap')
    if 'review-pix' in args.methods and args.steps != 200:
        raise ValueError('ReView-pix uses its fixed 200-step recipe; omit it for shortened smoke checks')
    dataset_info = inspect_dataset(args.dataset, args.task)
    output = new_directory(args.output)
    started = time.monotonic()
    checkpoint_hash = file_hash(args.checkpoint)
    drift = sample_drift(args.level, args.camera_seed)
    manifest = {'schema': 'review.robomimic.run.v1', 'status': 'running', 'task': args.task,
                'checkpoint_sha256': checkpoint_hash, 'dataset': dataset_info,
                'level': args.level, 'camera_seed': args.camera_seed, 'drift': drift.as_dict(),
                'episodes': args.episodes, 'horizon': args.horizon,
                'eval_seed_base': args.eval_seed_base, 'methods': args.methods,
                'fit_steps': args.steps, 'identity_check': args.identity_check, 'source_count': 16, 'target_count': 4,
                'target_reset_seeds': [62001, 62002, 62003, 62004]}
    write_json(output / 'run.json', manifest)
    records, calibration = [], {}
    try:
        with repaired_render_lifecycle():
            runner = DPRunner(args.checkpoint, args.device, args.render_device)
            try:
                if runner.package['env_metadata']['env_name'] != dataset_info['env_name']:
                    raise ValueError('checkpoint and demonstration task differ')
                config = json.loads(runner.package['config'])
                source, source_meta = source_frames(args.dataset, config['train']['hdf5_filter_key'])
                target, target_meta = runner.collect_target(drift)
                torch.save(source, output / 'source16.pt')
                torch.save(target, output / 'target4.pt')
                write_json(output / 'references.json', {'source': source_meta, 'target': target_meta})
                binding = GeometryBinding(runner.focal)
                homography = runner.table_plane_homography(args.task)
                calibrate = Calibrator(runner, source, target, binding, args,
                                       source_meta['images_sha256'], checkpoint_hash)
                warps = {'no_adapt': None}
                for method in args.methods:
                    if method in ('no_adapt', 'actmad', 'adabn'):
                        warps[method] = None
                        continue
                    warps[method], calibration[method] = calibrate(method, output, homography)
                    calibration[method]['table_plane_error_px'] = warp_distance_px(
                        torch.eye(3) if warps[method] is None else warps[method].homography().detach(),
                        torch.as_tensor(homography))
                write_json(output / 'calibration.json', calibration)
                for method in args.methods:
                    handle = restore = None
                    if method in ('actmad', 'adabn'):
                        restore, calibration[method] = adapt_encoder(method, runner, source, target)
                        write_json(output / 'calibration.json', calibration)
                    if warps[method] is not None:
                        handle = FullFrameCropWarpHandle(runner.cropper, warps[method], binding)
                        handle.enable()
                    try:
                        for episode in range(args.episodes):
                            record = runner.rollout(drift, episode, args.eval_seed_base, args.horizon)
                            records.append({**record, 'method': method})
                            write_json(output / 'episodes.json', records)
                            print(f"{args.task} {args.level} camera={args.camera_seed} {method} "
                                  f"episode={episode} success={record['success']}", flush=True)
                    finally:
                        if handle is not None:
                            handle.remove()
                        if restore is not None:
                            restore()
                validate_pairing(records)
            finally:
                runner.close()
        manifest.update(status='complete', paired_initial_states=True,
                        elapsed_seconds=time.monotonic() - started,
                        success_rates={m: sum(r['success'] for r in records if r['method'] == m) / args.episodes
                                       for m in args.methods})
        write_json(output / 'run.json', manifest)
    except Exception as error:
        manifest.update(status='failed', error=f'{type(error).__name__}: {error}')
        write_json(output / 'run.json', manifest)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--task', choices=('lift', 'can', 'square'), required=True)
    parser.add_argument('--level', choices=('clean', *LEVELS), default='L2')
    parser.add_argument('--camera-seed', type=int, default=15)
    parser.add_argument('--methods', nargs='+', choices=METHODS,
                        default=['no_adapt', 'review', 'review-pix'])
    parser.add_argument('--identity-check', action='store_true',
                        help='keep the identity when the fit is within calibration noise')
    parser.add_argument('--imagenet-weights', help='local torchvision resnet18 state dict')
    parser.add_argument('--episodes', type=int, default=25)
    parser.add_argument('--horizon', type=int, default=300)
    parser.add_argument('--eval-seed-base', type=int, default=70100)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--render-device', type=int, default=0)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    if args.methods[0] != 'no_adapt' or len(set(args.methods)) != len(args.methods):
        parser.error('methods must be unique and begin with no_adapt for pairing')
    run(args)


if __name__ == '__main__':
    main()
