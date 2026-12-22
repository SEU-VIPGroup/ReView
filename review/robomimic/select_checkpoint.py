"""Select by nominal training-rollout success, without using drift evaluations."""
import argparse
from pathlib import Path
import re


def select_checkpoint(directory):
    candidates = []
    for path in Path(directory).rglob('model_epoch_*.pth'):
        score = re.search(r'_success_([0-9]+(?:\.[0-9]+)?)', path.stem)
        epoch = re.search(r'model_epoch_(\d+)', path.stem)
        if score and epoch:
            candidates.append((float(score.group(1)), -int(epoch.group(1)), str(path.resolve())))
    if not candidates:
        raise FileNotFoundError('no checkpoints with nominal rollout success in their filename')
    # Use the earlier epoch to break success-rate ties.
    return Path(max(candidates)[2])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, help='one training run directory, containing models/')
    args = parser.parse_args(argv)
    print(select_checkpoint(args.run))


if __name__ == '__main__':
    main()
