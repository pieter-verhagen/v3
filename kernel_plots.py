"""
Assignment 2 - 1D plots of G, G' and G'' that verify the truncation limits visually.

Each panel shows the continuous function, the sampled kernel and the truncation
limits, and the title states how much of the function's absolute area is cut off.
"""
import matplotlib.pyplot as plt
import numpy as np

import kernels
from common import save_figure

PLOT_SIGMA = 4.0
PLOT_RANGE = 6.0
CURVES = [
    ("G", kernels.gaussian, kernels.gaussian_1d, kernels.GAUSSIAN_EXTENT),
    ("G'", kernels.gaussian_d1, kernels.gaussian_d1_1d, kernels.D1_EXTENT),
    ("G''", kernels.gaussian_d2, kernels.gaussian_d2_1d, kernels.D2_EXTENT),
]


def run(sigma=PLOT_SIGMA):
    """Save the 1D kernel figure and return its path."""
    x = np.linspace(-PLOT_RANGE * sigma, PLOT_RANGE * sigma, 4001)
    fig, axes = plt.subplots(1, len(CURVES), figsize=(12, 3.5))
    for ax, (name, function, sampled, extent) in zip(axes, CURVES):
        plot_curve(ax, x, name, function, sampled, extent, sigma)
    fig.suptitle(f"1D Gaussian and derivatives, sigma = {sigma:g} px")
    fig.tight_layout()
    path = save_figure(fig, "kernels_1d.png")
    print(f"Kernel plots: {path}")
    return path


def plot_curve(ax, x, name, function, sampled, extent, sigma):
    samples = kernels.sample_points(sigma, extent)
    ax.plot(x, function(x, sigma), color="black", linewidth=1, label="continuous")
    ax.plot(samples, sampled(sigma), "o", markersize=3, color="tab:blue", label="sampled kernel")
    for limit in (-extent * sigma, extent * sigma):
        ax.axvline(limit, color="tab:red", linestyle="--", linewidth=1)
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.set_title(f"{name}, cut at ±{extent}σ, {lost_fraction(function, extent, sigma):.2%} area lost")
    ax.set_xlabel("x [px]")
    ax.legend(fontsize=7, loc="best")


def lost_fraction(function, extent, sigma):
    """Fraction of the integral of |function| that lies outside ±extent * sigma."""
    x = np.linspace(-10 * sigma, 10 * sigma, 200001)
    magnitude = np.abs(function(x, sigma))
    outside = np.abs(x) > extent * sigma
    return magnitude[outside].sum() / magnitude.sum()


if __name__ == "__main__":
    run()
