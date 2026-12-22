"""Run all four severities and five camera seeds for one DP task."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
from .benchmark import METHODS
from .common import file_hash
from .drift import LEVELS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('lift', 'can', 'square'), required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--render-device', type=int, default=0)
    parser.add_argument('--levels', nargs='+', default=['L0','L1','L2','L3'], choices=list(LEVELS))
    parser.add_argument('--camera-seeds', nargs='+', type=int, default=list(range(15,20)))
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=['no_adapt', 'review', 'review-pix'])
    parser.add_argument('--imagenet-weights', help='local torchvision resnet18 state dict')
    parser.add_argument('--execute', action='store_true', help='otherwise print the commands')
    parser.add_argument('--resume', action='store_true', help='skip completed matching conditions')
    args = parser.parse_args(argv)
    checkpoint_hash = file_hash(args.checkpoint) if args.execute else None
    for level in args.levels:
        for camera in args.camera_seeds:
            directory = Path(args.output) / args.task / level / f'camera_{camera}'
            if args.execute and directory.exists():
                record = json.loads((directory/'run.json').read_text()) if (directory/'run.json').exists() else {}
                matches = (record.get('status') == 'complete' and record.get('checkpoint_sha256') == checkpoint_hash
                           and record.get('task') == args.task and record.get('level') == level
                           and record.get('camera_seed') == camera and record.get('episodes') == 25
                           and record.get('horizon') == 300 and record.get('eval_seed_base') == 70100
                           and record.get('fit_steps') == 200
                           and record.get('methods') == args.methods)
                if args.resume and matches:
                    print(f'Skipping completed {directory}')
                    continue
                raise RuntimeError(f'existing condition is incomplete or incompatible: {directory}; use a new output root')
            command = [sys.executable, '-m', 'review.robomimic.benchmark', '--task', args.task,
                       '--checkpoint', args.checkpoint, '--dataset', args.dataset,
                       '--level', level, '--camera-seed', str(camera), '--device', args.device,
                       '--render-device', str(args.render_device), '--methods', *args.methods,
                       '--output', str(directory)]
            if args.imagenet_weights:
                command += ['--imagenet-weights', args.imagenet_weights]
            print(shlex.join(command), flush=True)
            if args.execute:
                # One process per condition keeps native renderer lifetimes bounded.
                subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
