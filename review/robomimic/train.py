"""Train the paper's Diffusion Policy through robomimic's official implementation."""
import argparse
import json
from pathlib import Path
import torch
from .data import inspect_dataset
from .common import write_json


def resolve_config(config_path, dataset, output, name, device, smoke=False):
    cfg = json.loads(Path(config_path).read_text())
    cfg['train']['data'] = [{'path': str(Path(dataset).expanduser().resolve())}]
    cfg['train']['output_dir'] = str(Path(output).expanduser().resolve())
    cfg['train']['cuda'] = str(device).startswith('cuda')
    cfg['experiment']['name'] = name
    if smoke:
        cfg['train'].update(num_epochs=1, batch_size=2, num_data_workers=0)
        cfg['experiment']['epoch_every_n_steps'] = 2
        cfg['experiment']['rollout']['enabled'] = False
        cfg['experiment']['save'].update(enabled=False, every_n_epochs=None,
                                         on_best_rollout_success_rate=False)
        cfg['experiment']['logging'].update(log_tb=False, terminal_output_to_txt=False)
    return cfg


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', default='outputs/training')
    parser.add_argument('--name', required=True, help='new run name')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--smoke', action='store_true', help='two training batches, no rollouts; backend still saves its latest checkpoint')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    cfg = resolve_config(args.config, args.dataset, args.output, args.name, args.device, args.smoke)
    if args.dry_run:
        print(json.dumps(cfg, indent=2))
        return
    run = Path(cfg['train']['output_dir']) / args.name
    if run.exists():
        parser.error('run directory exists; choose a new --name')
    info = inspect_dataset(args.dataset)
    if not args.smoke and info['episodes'] != 200:
        parser.error('paper training expects 200 demonstrations')
    if args.device.startswith('cuda'):
        torch.cuda.set_device(torch.device(args.device))
    from robomimic.config import config_factory
    from robomimic.scripts.train import train
    config = config_factory('diffusion_policy')
    with config.values_unlocked():
        config.update(cfg)
    config.lock()
    # Call train directly: exceptions must produce a nonzero exit code.
    train(config, device=torch.device(args.device))
    write_json(run / 'resolved_config.json', cfg)
    write_json(run / 'completed.json', {'status': 'complete', 'smoke': args.smoke})


if __name__ == '__main__':
    main()
