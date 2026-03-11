#!/usr/bin/env python3
"""
Alignment diagnostic: overlay ERA5 (regridded coarse) and DAYMET (fine) to
check spatial alignment for tmax, tmin, and vp.

Produces a 5×5 grid of 512×512 patches per variable.
Each patch is an RGB image:
  Red   channel = normalised ERA5
  Green channel = normalised DAYMET
  → Yellow/olive = both agree  (aligned)
  → Red-only     = ERA5 high, DAYMET low
  → Green-only   = DAYMET high, ERA5 low

Per-patch Pearson r is shown in each subplot title.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

DATA_DIR      = Path(__file__).parent
PROCESSED_DIR = DATA_DIR / "processed" / "pretrain"

PATCH_SIZE = 512
N_PATCHES  = 25          # 5 × 5 grid
VARIABLES  = ['tmax', 'tmin', 'vp']
SEED       = 42

# Use three different days to sample temporal diversity:
#   day  15  → mid-January (winter)
#   day 180  → late June   (summer)
#   day 270  → late September (autumn)
DAY_INDICES = [15, 180, 270]


def pearson_r(a, b):
    """Pearson correlation ignoring NaN."""
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 10:
        return np.nan
    a_, b_ = a[mask], b[mask]
    return float(np.corrcoef(a_, b_)[0, 1])


def make_rgb_overlay(era5, daymet, vmin, vmax):
    """
    Normalise both arrays to [0,1] using shared range,
    then pack into an RGB image (Red=ERA5, Green=DAYMET).
    NaN pixels → mid-grey (0.5, 0.5, 0.5).
    """
    scale = vmax - vmin + 1e-8
    r = np.clip((era5   - vmin) / scale, 0, 1).astype(np.float32)
    g = np.clip((daymet - vmin) / scale, 0, 1).astype(np.float32)
    b = np.zeros_like(r)

    rgb = np.stack([r, g, b], axis=-1)

    # Grey out pixels where either source is NaN
    nan_mask = ~np.isfinite(era5) | ~np.isfinite(daymet)
    rgb[nan_mask] = 0.5

    return rgb


def run_variable(var, coarse_data, fine_data, tops, lefts, day_idx, out_path):
    coarse_day = coarse_data[var][day_idx]   # (H, W)
    fine_day   = fine_data[var][day_idx]     # (H, W)

    # Shared colour scale from valid pixels of both arrays
    both = np.concatenate([
        coarse_day[np.isfinite(coarse_day)].ravel(),
        fine_day[np.isfinite(fine_day)].ravel(),
    ])
    vmin = float(np.percentile(both, 2))
    vmax = float(np.percentile(both, 98))

    fig, axes = plt.subplots(5, 5, figsize=(22, 22))
    fig.patch.set_facecolor('#111111')

    unit  = '°C' if var in ('tmax', 'tmin') else 'Pa'
    title = (
        f'Alignment Check  —  {var}  (day {day_idx})\n'
        f'Red = ERA5 coarse  |  Green = DAYMET fine  |  '
        f'Yellow = aligned  |  Patch {PATCH_SIZE}×{PATCH_SIZE} px  |  '
        f'Range [{vmin:.1f}, {vmax:.1f}] {unit}'
    )
    fig.suptitle(title, fontsize=12, color='white', fontweight='bold')

    for i, (top, left) in enumerate(zip(tops, lefts)):
        row, col = divmod(i, 5)
        ax = axes[row, col]

        era5_p   = coarse_day[top:top+PATCH_SIZE, left:left+PATCH_SIZE]
        daymet_p = fine_day[top:top+PATCH_SIZE,   left:left+PATCH_SIZE]

        rgb = make_rgb_overlay(era5_p, daymet_p, vmin, vmax)
        r   = pearson_r(era5_p, daymet_p)

        ax.imshow(rgb, aspect='equal', interpolation='nearest')
        ax.set_facecolor('#111111')

        r_str = f'r={r:.3f}' if np.isfinite(r) else 'r=n/a'
        colour = '#00ff88' if (np.isfinite(r) and r > 0.7) else '#ff4444'
        ax.set_title(
            f'P{i+1}  ({top},{left})  {r_str}',
            fontsize=7, color=colour, pad=2,
        )
        ax.axis('off')

    # Legend
    legend_handles = [
        mpatches.Patch(facecolor=(0.8, 0.0, 0.0), label='ERA5 high / DAYMET low'),
        mpatches.Patch(facecolor=(0.0, 0.8, 0.0), label='DAYMET high / ERA5 low'),
        mpatches.Patch(facecolor=(0.7, 0.7, 0.0), label='Both agree (aligned)'),
        mpatches.Patch(facecolor=(0.0, 0.0, 0.0), label='Both low'),
        mpatches.Patch(facecolor=(0.5, 0.5, 0.5), label='NaN / no data'),
    ]
    fig.legend(handles=legend_handles, loc='lower center', ncol=5,
               fontsize=9, framealpha=0.8,
               bbox_to_anchor=(0.5, 0.01), facecolor='#222222',
               labelcolor='white')

    plt.tight_layout(rect=[0, 0.04, 1, 0.97])
    plt.savefig(out_path, dpi=100, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print(f'  Saved: {out_path}')


def main():
    print('Loading coarse (ERA5 regridded)...')
    coarse_data = np.load(PROCESSED_DIR / 'coarse_2023.npz')
    print('Loading fine (DAYMET)...')
    fine_data = np.load(PROCESSED_DIR / 'fine_2023.npz')

    _, H, W = coarse_data['tmax'].shape
    print(f'Domain: {H}×{W}')

    max_top  = H - PATCH_SIZE
    max_left = W - PATCH_SIZE
    if max_top <= 0 or max_left <= 0:
        raise ValueError(f'Domain {H}×{W} too small for {PATCH_SIZE}×{PATCH_SIZE} patches')

    # Deterministic patch locations spread across the domain
    rng   = np.random.default_rng(SEED)
    tops  = rng.integers(0, max_top  + 1, size=N_PATCHES)
    lefts = rng.integers(0, max_left + 1, size=N_PATCHES)

    for day_idx in DAY_INDICES:
        print(f'\n--- Day {day_idx} ---')
        for var in VARIABLES:
            out = DATA_DIR / f'alignment_{var}_day{day_idx:03d}.png'
            print(f'  {var}...', end=' ', flush=True)
            run_variable(var, coarse_data, fine_data, tops, lefts, day_idx, out)

    print('\nDone.')


if __name__ == '__main__':
    main()
