"""
Climate Model wrapper for ClimateDiffuse SEA downscaling.

This module imports the base model from ClimateDiffuse and configures it
with the correct channel counts for multi-variable DAYMET downscaling.
"""

import sys
from pathlib import Path

# Add ClimateDiffuse source to path for importing
CLIMATEDIFFUSE_SRC = Path(__file__).parent.parent.parent / "ClimateDiffuse" / "src"
if str(CLIMATEDIFFUSE_SRC) not in sys.path:
    sys.path.insert(0, str(CLIMATEDIFFUSE_SRC))

# Import base models from ClimateDiffuse
from Network import EDMPrecond, UNet

# Import our configuration
from model_config import (
    N_OUT_CHANNELS,
    N_OUT_CHANNELS_PRETRAIN,
    N_OUT_CHANNELS_FINETUNE,
    N_CONDITION_CHANNELS,
    N_IN_CHANNELS_DIFFUSION,
    N_IN_CHANNELS_DIFFUSION_PRETRAIN,
    N_IN_CHANNELS_DIFFUSION_FINETUNE,
    IMG_RESOLUTION,
    get_model_config,
)


def create_diffusion_model(
    img_resolution=IMG_RESOLUTION,
    in_channels=N_IN_CHANNELS_DIFFUSION,
    out_channels=N_OUT_CHANNELS,
    label_dim=2,
    **kwargs
):
    """
    Create an EDM diffusion model with correct channel counts for DAYMET downscaling.

    Args:
        img_resolution: Tuple of (W, H) for image resolution
        in_channels: Total input channels (noisy target + conditioning)
        out_channels: Number of output channels (DAYMET variables)
        label_dim: Dimension of class labels (default 2: day_of_year, hour)
        **kwargs: Additional arguments passed to EDMPrecond

    Returns:
        EDMPrecond model instance
    """
    model = EDMPrecond(
        img_resolution=img_resolution,
        in_channels=in_channels,
        out_channels=out_channels,
        label_dim=label_dim,
        **kwargs
    )
    return model


def create_unet_model(
    img_resolution=IMG_RESOLUTION,
    in_channels=N_CONDITION_CHANNELS,
    out_channels=N_OUT_CHANNELS,
    label_dim=2,
    use_diffuse=False,
    **kwargs
):
    """
    Create a UNet model (non-diffusion) with correct channel counts.

    Args:
        img_resolution: Tuple of (W, H) for image resolution
        in_channels: Number of conditioning input channels
        out_channels: Number of output channels (DAYMET variables)
        label_dim: Dimension of class labels (default 2: day_of_year, hour)
        use_diffuse: Whether to use diffusion noise embeddings (default False)
        **kwargs: Additional arguments passed to UNet

    Returns:
        UNet model instance
    """
    model = UNet(
        img_resolution=img_resolution,
        in_channels=in_channels,
        out_channels=out_channels,
        label_dim=label_dim,
        use_diffuse=use_diffuse,
        **kwargs
    )
    return model


class ClimateDownscalingModel:
    """
    Wrapper class for climate downscaling models.

    Provides a unified interface for both diffusion and UNet models,
    with utilities for loading checkpoints and running inference.
    """

    def __init__(self, model_type='diffusion', **kwargs):
        """
        Initialize the climate downscaling model.

        Args:
            model_type: 'diffusion' or 'unet'
            **kwargs: Arguments passed to the model constructor
        """
        self.model_type = model_type

        if model_type == 'diffusion':
            self.model = create_diffusion_model(**kwargs)
        elif model_type == 'unet':
            self.model = create_unet_model(**kwargs)
        else:
            raise ValueError(f"Unknown model_type: {model_type}. Use 'diffusion' or 'unet'")

    def to(self, device):
        """Move model to device."""
        self.model.to(device)
        return self

    def train(self):
        """Set model to training mode."""
        self.model.train()

    def eval(self):
        """Set model to evaluation mode."""
        self.model.eval()

    def parameters(self):
        """Get model parameters."""
        return self.model.parameters()

    def state_dict(self):
        """Get model state dict."""
        return self.model.state_dict()

    def load_state_dict(self, state_dict, strict=True):
        """Load model state dict."""
        self.model.load_state_dict(state_dict, strict=strict)

    def __call__(self, *args, **kwargs):
        """Forward pass."""
        return self.model(*args, **kwargs)


def create_diffusion_model_for_mode(mode='pretrain', **kwargs):
    """
    Create a diffusion model configured for pretrain or finetune mode.

    Args:
        mode: 'pretrain' (5 output channels) or 'finetune' (4 output channels)
        **kwargs: Additional arguments passed to create_diffusion_model

    Returns:
        EDMPrecond model instance with correct channel counts
    """
    config = get_model_config(mode)
    return create_diffusion_model(
        in_channels=config['n_in_channels_diffusion'],
        out_channels=config['n_out_channels'],
        **kwargs
    )


def create_unet_model_for_mode(mode='pretrain', **kwargs):
    """
    Create a UNet model configured for pretrain or finetune mode.

    Args:
        mode: 'pretrain' (5 output channels) or 'finetune' (4 output channels)
        **kwargs: Additional arguments passed to create_unet_model

    Returns:
        UNet model instance with correct channel counts
    """
    config = get_model_config(mode)
    return create_unet_model(
        in_channels=config['n_condition_channels'],
        out_channels=config['n_out_channels'],
        **kwargs
    )


# Convenience function to get model info
def get_model_info(mode='pretrain'):
    """Get model configuration information for a mode."""
    config = get_model_config(mode)
    info = {
        'Mode': mode,
        'Output channels': config['n_out_channels'],
        'Conditioning channels': config['n_condition_channels'],
        'Total input channels (diffusion)': config['n_in_channels_diffusion'],
        'Target variables': config['target_variables'],
        'Image resolution (W, H)': IMG_RESOLUTION,
    }
    return info


if __name__ == '__main__':
    import torch

    print("=" * 60)
    print("Testing ClimateModel imports and instantiation")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    batch_size = 2
    H, W = IMG_RESOLUTION[1], IMG_RESOLUTION[0]

    # Test both pretrain and finetune modes
    for mode in ['pretrain', 'finetune']:
        print(f"\n{'='*40}")
        print(f"Testing {mode.upper()} mode")
        print(f"{'='*40}")

        config = get_model_config(mode)
        n_out = config['n_out_channels']
        n_cond = config['n_condition_channels']
        n_in_diff = config['n_in_channels_diffusion']

        print(f"  Output channels: {n_out}")
        print(f"  Condition channels: {n_cond}")
        print(f"  Diffusion input channels: {n_in_diff}")

        # Test diffusion model
        print(f"\n  Creating diffusion model...")
        diff_model = create_diffusion_model_for_mode(mode)
        diff_model.to(device)

        x_noisy = torch.randn(batch_size, n_out, H, W, device=device)
        sigma = torch.ones(batch_size, device=device) * 0.5
        condition_img = torch.randn(batch_size, n_cond, H, W, device=device)
        class_labels = torch.rand(batch_size, 2, device=device)

        with torch.no_grad():
            output = diff_model(x_noisy, sigma, condition_img, class_labels)

        expected_shape = (batch_size, n_out, H, W)
        assert output.shape == expected_shape, f"Shape mismatch: {output.shape} != {expected_shape}"
        print(f"  [PASS] Diffusion output shape: {output.shape}")

        # Test UNet model
        print(f"\n  Creating UNet model...")
        unet_model = create_unet_model_for_mode(mode)
        unet_model.to(device)

        unet_input = torch.randn(batch_size, n_cond, H, W, device=device)
        with torch.no_grad():
            output = unet_model(unet_input, class_labels=class_labels)

        assert output.shape == expected_shape, f"Shape mismatch: {output.shape} != {expected_shape}"
        print(f"  [PASS] UNet output shape: {output.shape}")

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
