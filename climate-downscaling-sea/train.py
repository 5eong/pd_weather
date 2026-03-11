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
import os
import signal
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

    # Add common parameters
    cmd.extend(['--epochs', str(cfg.get('epochs', 10))])
    cmd.extend(['--batch_size', str(cfg.get('batch_size', 4))])
    cmd.extend(['--lr', str(cfg.get('lr', 1e-4))])

    if not cfg.get('augment', True):
        cmd.append('--no_augment')

    if cfg.get('use_chelsa', False):
        cmd.append('--use_chelsa')

    cmd.extend(['--checkpoint_dir', cfg.get('checkpoint_dir', 'checkpoints')])

    # Common eval / epoch-limit parameters
    cmd.extend(['--val_interval', str(cfg.get('val_interval', 5))])
    cmd.extend(['--val_samples', str(cfg.get('val_samples', 20))])
    cmd.extend(['--diffusion_steps', str(cfg.get('diffusion_steps', 18))])
    cmd.extend(['--num_ensemble', str(cfg.get('num_ensemble', 10))])

    max_patches = cfg.get('max_patches_per_epoch', 0)
    if max_patches > 0:
        cmd.extend(['--max_patches_per_epoch', str(max_patches)])

    # Model architecture parameters
    cmd.extend(['--model_channels', str(cfg.get('model_channels', 128))])
    channel_mult = cfg.get('channel_mult', [1, 2, 2, 4])
    cmd.extend(['--channel_mult'] + [str(x) for x in channel_mult])
    cmd.extend(['--num_blocks', str(cfg.get('num_blocks', 2))])
    attn_res = cfg.get('attn_resolutions', [24, 12])
    cmd.extend(['--attn_resolutions'] + [str(x) for x in attn_res])
    cmd.extend(['--dropout', str(cfg.get('dropout', 0.1))])
    if cfg.get('use_fp16', False):
        cmd.append('--use_fp16')

    # Noise schedule
    cmd.extend(['--P_mean', str(cfg.get('P_mean', -1.2))])
    cmd.extend(['--P_std', str(cfg.get('P_std', 1.2))])

    # EMA
    cmd.extend(['--ema_decay', str(cfg.get('ema_decay', 0.9999))])

    # Sampler
    cmd.extend(['--sampler', cfg.get('sampler', 'euler')])

    # Conditioning mode
    cmd.extend(['--conditioning', cfg.get('conditioning', 'concat')])
    cmd.extend(['--cfg_dropout', str(cfg.get('cfg_dropout', 0.1))])
    cmd.extend(['--guidance_scale', str(cfg.get('guidance_scale', 1.5))])

    # TensorBoard log dir
    tb_cfg = config.get('tensorboard', {})
    log_base = tb_cfg.get('log_dir', 'runs')
    log_dir = f"{log_base}/{mode}"
    cmd.extend(['--log_dir', log_dir])

    # Mode-specific parameters
    if mode == 'pretrain':
        cmd.extend(['--test_fraction', str(cfg.get('test_fraction', 0.05))])
        cmd.extend(['--split_seed', str(cfg.get('split_seed', 42))])

    elif mode == 'finetune':
        if 'pretrained_checkpoint' in cfg:
            cmd.extend(['--checkpoint', cfg['pretrained_checkpoint']])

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

    # Start TensorBoard if enabled
    tb_cfg = config.get('tensorboard', {})
    tb_process = None
    if tb_cfg.get('enabled', False):
        log_dir = Path(tb_cfg.get('log_dir', 'runs'))
        log_dir.mkdir(parents=True, exist_ok=True)
        port = tb_cfg.get('port', 6006)

        print(f"Starting TensorBoard on port {port}...")
        try:
            tb_process = subprocess.Popen(
                [sys.executable, '-m', 'tensorboard.main', 'serve',
                 '--logdir', str(log_dir), '--bind_all', '--port', str(port)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                preexec_fn=os.setpgrp,  # detach from parent process group
            )
            print(f"TensorBoard running at http://localhost:{port}")
        except Exception as e:
            print(f"WARNING: Failed to start TensorBoard: {e}")
            print("  Training will continue without TensorBoard.")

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
    finally:
        if tb_process is not None:
            print("Stopping TensorBoard...")
            try:
                os.killpg(os.getpgid(tb_process.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass


if __name__ == "__main__":
    main()
