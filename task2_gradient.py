"""
Assignment 2 - Task 2: gradient magnitude from Gaussian derivatives, sigma = 1, 2, 4, 8.

Lx is the image convolved with G' along x and G along y, Ly the other way round
(kernels.gaussian_d1_1d is truncated at 3.4 sigma). The magnitude is sqrt(Lx^2 + Ly^2).

Two displays are produced for the image:
- each sigma rescaled to its own [0, 1] range, to show which structures are found
- sigma * |grad L| on one shared scale, to compare edge strength across scales
  (for an ideal step edge sigma * |grad L| has the same peak for every sigma)
"""
import matplotlib.pyplot as plt
import numpy as np

import kernels
from common import SIGMAS, save_figure, save_grid, to_display
from test_images import make_square

PROFILE_HALF_WIDTH = 32


def gradient(image, sigma):
    """Return (Lx, Ly), the Gaussian-derivative estimates of the image gradient at scale sigma."""
    d1, g = kernels.gaussian_d1_1d(sigma), kernels.gaussian_1d(sigma)
    return kernels.convolve_separable(image, d1, g), kernels.convolve_separable(image, g, d1)


def gradient_magnitude(image, sigma):
    """Return |grad L| = sqrt(Lx^2 + Ly^2) at scale sigma."""
    return np.hypot(*gradient(image, sigma))


def run(image):
    """Save the gradient-magnitude figures for the image and the test square."""
    print("Task 2 - Gradient magnitude")
    magnitudes = [gradient_magnitude(image, sigma) for sigma in SIGMAS]
    print(f"  {save_image_grid(magnitudes)}")
    print(f"  {save_square_figure()}")


def save_image_grid(magnitudes):
    normalised = [sigma * magnitude for sigma, magnitude in zip(SIGMAS, magnitudes)]
    shared_max = max(n.max() for n in normalised)
    images = [to_display(m) for m in magnitudes] + [n / shared_max for n in normalised]
    titles = ([f"|∇L|, σ = {s}, max {m.max():.3f}" for s, m in zip(SIGMAS, magnitudes)]
              + [f"σ·|∇L|, σ = {s} (shared scale)" for s in SIGMAS])
    return save_grid(images, titles, "task2_gradient.png", ncols=len(SIGMAS))


def save_square_figure():
    """Gradient magnitude of the test square, with a cut through its left edge for every sigma."""
    square = make_square()
    row = square.shape[0] // 2
    edge = (square.shape[1] - np.count_nonzero(square[row] == 0)) // 2
    columns = np.arange(edge - PROFILE_HALF_WIDTH, edge + PROFILE_HALF_WIDTH)
    positions = columns - (edge - 0.5)

    fig, axes = plt.subplots(1, len(SIGMAS) + 1, figsize=(4 * (len(SIGMAS) + 1), 4),
                             gridspec_kw={"width_ratios": [1] * len(SIGMAS) + [1.6]})
    for ax, sigma in zip(axes, SIGMAS):
        magnitude = gradient_magnitude(square, sigma)
        ax.imshow(to_display(magnitude), cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(f"σ = {sigma}")
        ax.axis("off")
        plot_profile(axes[-1], positions, magnitude[row, columns], sigma)
    axes[-1].set_xlabel("distance from the edge [px]")
    axes[-1].set_ylabel("|∇L|")
    axes[-1].set_title("Cut through the left edge")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    return save_figure(fig, "task2_square.png")


def plot_profile(ax, positions, profile, sigma):
    # The step lies between two pixels, so the nearest samples are 0.5 px from its centre.
    expected_peak = kernels.gaussian(0.5, sigma)
    print(f"  sigma={sigma}: edge peak |grad L| = {profile.max():.4f} (continuous theory {expected_peak:.4f}), "
          f"sigma*peak = {sigma * profile.max():.4f}")
    ax.plot(positions, profile, label=f"σ = {sigma}, peak {profile.max():.3f}")
