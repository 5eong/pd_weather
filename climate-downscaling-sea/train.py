#!/usr/bin/env python3
"""
Unified training script for ClimateDiffuse SEA Downscaling.

Loads configuration from configs/train_config.yaml and launches
either pretrain or finetune training.

Usage:
    python train.py pretrain [--config path/to/config.yaml]
    python train.py finetune [--config path/to/config.yaml]
"""

import argparse
import sys
import subprocess
from pathlib import Path

try:
    import yaml
except ImportError:
    print("ERROR: PyYAML not installed. Install with: pip install pyyaml")
    sys.exit(1)


def load_config(config_path: Path) -> dict:
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def build_command(mode: str, config: dict, extra_args: list) -> list:
    """Build command line arguments for training script."""
    if mode == 'pretrain':
        script = "src/TrainDiffusion_Daymet.py"
        cfg = config['pretrain']
    elif mode == 'finetune':
        script = "src/TrainDiffusion_SEA.py"
        cfg = config['finetune']
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Build command (with unbuffered output for real-time logs)
    cmd = [sys.executable, '-u', script]

    # Add config parameters
    cmd.extend(['--epochs', str(cfg.get('epochs', 10))])
    cmd.extend(['--batch_size', str(cfg.get('batch_size', 4))])
    cmd.extend(['--lr', str(cfg.get('lr', 1e-4))])
    cmd.extend(['--patch_size', str(cfg.get('patch_size', 128))])
    cmd.extend(['--patches_per_image', str(cfg.get('patches_per_image', 1))])

    if not cfg.get('augment', True):
        cmd.append('--no_augment')

    if cfg.get('use_chelsa', False):
        cmd.append('--use_chelsa')

    cmd.extend(['--checkpoint_dir', cfg.get('checkpoint_dir', 'checkpoints')])

    # Mode-specific parameters
    if mode == 'finetune':
        if 'pretrained_checkpoint' in cfg:
            cmd.extend(['--checkpoint', cfg['pretrained_checkpoint']])
        cmd.extend(['--val_interval', str(cfg.get('val_interval', 5))])
        cmd.extend(['--val_samples', str(cfg.get('val_samples', 20))])
        cmd.extend(['--diffusion_steps', str(cfg.get('diffusion_steps', 18))])
        cmd.extend(['--num_ensemble', str(cfg.get('num_ensemble', 10))])

        # Train/test split parameters
        if cfg.get('split', False):
            cmd.append('--split')
            cmd.extend(['--test_fraction', str(cfg.get('test_fraction', 0.2))])
            cmd.extend(['--split_seed', str(cfg.get('split_seed', 42))])

    # Add any extra command-line arguments
    cmd.extend(extra_args)

    return cmd


def main():
    parser = argparse.ArgumentParser(
        description="Train ClimateDiffuse model with config file",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train.py pretrain
  python train.py finetune
  python train.py pretrain --config my_config.yaml
  python train.py finetune -- --max_steps 10  # Pass extra args after --
        """
    )
    parser.add_argument('mode', choices=['pretrain', 'finetune'],
                       help="Training mode")
    parser.add_argument('--config', type=str,
                       default='src/train_config.yaml',
                       help="Path to config file (default: src/train_config.yaml)")
    parser.add_argument('extra_args', nargs='*',
                       help="Extra arguments to pass to training script")

    args = parser.parse_args()

    # Load config
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"ERROR: Config file not found: {config_path}")
        sys.exit(1)

    print(f"Loading config from: {config_path}")
    config = load_config(config_path)

    # Build command
    cmd = build_command(args.mode, config, args.extra_args)

    # Display command
    print("\n" + "=" * 70)
    print(f"Starting {args.mode.upper()} training")
    print("=" * 70)
    print(f"Command: {' '.join(cmd)}")
    print("=" * 70 + "\n")

    # Run training
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"\nERROR: Training failed with exit code {e.returncode}")
        sys.exit(e.returncode)
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        sys.exit(1)


if __name__ == "__main__":
    main()
