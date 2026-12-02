"""
Assignment 2 - shared helpers: image loading, display scaling and figure grids.

Conventions used by every task:
- images are grayscale float64 with values in [0, 1]
- non-negative results are shown with to_display, signed results with to_display_signed
- all figures use the gray colormap and are written to OUTPUT_DIR
"""
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SIGMAS = [1, 2, 4, 8]
BORDER_MODE = cv2.BORDER_REFLECT

ASSIGNMENT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ASSIGNMENT_DIR / "output"
DEFAULT_IMAGE = ASSIGNMENT_DIR / "peppers.jpg"


def load_grayscale(path):
    """Load an image as a grayscale float64 array with values in [0, 1]."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image.astype(np.float64) / 255.0


def to_display(image):
    """Linearly rescale a non-negative result (blur, gradient magnitude) to [0, 1]."""
    low, high = image.min(), image.max()
    if high == low:
        return np.zeros_like(image)
    return (image - low) / (high - low)


def to_display_signed(image):
    """Map a signed result (LoG, DoG) to [0, 1] symmetrically so that 0 becomes mid-gray."""
    limit = np.abs(image).max()
    if limit == 0:
        return np.full_like(image, 0.5)
    return 0.5 + 0.5 * image / limit


def save_grid(images, titles, filename, suptitle=None, ncols=None):
    """Save display-ready images ([0, 1]) as one grid figure in OUTPUT_DIR and return its path."""
    ncols = ncols or len(images)
    nrows = int(np.ceil(len(images) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, image, title in zip(axes.flat, images, titles):
        ax.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(title)
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    return save_figure(fig, filename)


def save_figure(fig, filename):
    """Write a Matplotlib figure to OUTPUT_DIR, close it and return its path."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
