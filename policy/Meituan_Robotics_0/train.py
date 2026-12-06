"""Supervised fine-tuning of the released MR0 RoboDojo policy."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
import yaml

from XPolicyLab.utils.checkpoint_resolver import build_run_dir_name
from .model import load_network
from .runtime_config import install_paths
from .training_data import Demonstrations


def save_weights(network, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent) as tmp:
        torch.save(network.state_dict(), tmp)
        tmp.flush()
        os.link(tmp.name, target)


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError('MR0 training requires CUDA with the policy dependencies installed')
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    multi_gpu = int(os.environ.get('WORLD_SIZE', 1)) > 1
    if multi_gpu:
        dist.init_process_group('nccl')
    rank = dist.get_rank() if multi_gpu else 0
    torch.manual_seed(args.seed)
    policy = Path(__file__).resolve().parent
    run_name = build_run_dir_name(dict(bench_name='RoboDojo', ckpt_name=args.label,
                                       env_cfg_type='arx_x5', action_type='joint', seed=args.seed))
    target = policy / 'checkpoints' / run_name / 'checkpoints/model.pt'
    if target.exists():
        raise FileExistsError(target)
    paths = install_paths(args.assets)
    config = yaml.safe_load((paths['assets'] / 'config.yaml').read_text())
    stats = json.loads((paths['assets'] / 'dataset_statistics.json').read_text())
    if (config['framework']['action_model']['action_dim'] != args.action_dim
            or config['framework']['action_model']['prediction_type'] != 'sample'):
        raise ValueError('Expected the released RoboDojo joint sample-prediction checkpoint')
    dataset = Demonstrations(args.index, config, stats)
    sampler = DistributedSampler(dataset, shuffle=True, seed=args.seed) if multi_gpu else None
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler,
                        shuffle=sampler is None, collate_fn=list, num_workers=args.workers)
    network = load_network(config, paths, paths['checkpoint']).cuda().train()
    if not args.train_vlm:
        network.qwen_vl_interface.requires_grad_(False).eval()
    model = DistributedDataParallel(network, device_ids=[local_rank], find_unused_parameters=True) if multi_gpu else network
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    torch.manual_seed(args.seed + rank)
    step = epoch = 0
    while step < args.steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for examples in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model(examples)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite MR0 loss at step {step}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if rank == 0 and (step == 1 or step % 10 == 0):
                print(f'step={step} loss={loss.item():.6f}', flush=True)
            if step == args.steps:
                break
        epoch += 1
    if rank == 0:
        save_weights(network, target)
        print(f'Saved {target}', flush=True)
    if multi_gpu:
        dist.barrier()
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', required=True, type=Path)
    parser.add_argument('--assets', required=True, type=Path)
    parser.add_argument('--label', required=True)
    parser.add_argument('--action-dim', required=True, type=int)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--train-vlm', action='store_true', help='Also update the Qwen backbone and memory projection')
    args = parser.parse_args()
    if min(args.batch_size, args.steps, args.lr) <= 0 or args.workers < 0:
        parser.error('steps, batch size and learning rate must be positive; workers must be nonnegative')
    train(args)


if __name__ == '__main__':
    main()
