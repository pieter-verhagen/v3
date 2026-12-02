"""
Assignment 2 - Gaussian and Gaussian-derivative kernels, and separable convolution.

Kernels are the continuous functions sampled on the integer grid x = -r..r with
r = ceil(extent * sigma). The default extents follow the assignment text:
3.0 sigma for G, 3.4 sigma for G' and 3.8 sigma for G''.
"""
import cv2
import numpy as np

from common import BORDER_MODE

GAUSSIAN_EXTENT = 3.0
D1_EXTENT = 3.4
D2_EXTENT = 3.8


def gaussian(x, sigma):
    """Continuous 1D Gaussian G(x) = exp(-x^2 / 2 sigma^2) / (sqrt(2 pi) sigma)."""
    return np.exp(-x**2 / (2 * sigma**2)) / (np.sqrt(2 * np.pi) * sigma)


def gaussian_d1(x, sigma):
    """Continuous first derivative G'(x) = -x / sigma^2 * G(x)."""
    return -x / sigma**2 * gaussian(x, sigma)


def gaussian_d2(x, sigma):
    """Continuous second derivative G''(x) = (x^2 / sigma^4 - 1 / sigma^2) * G(x)."""
    return (x**2 / sigma**4 - 1 / sigma**2) * gaussian(x, sigma)


def sample_points(sigma, extent):
    """Integer sample positions -r..r with r = ceil(extent * sigma)."""
    radius = int(np.ceil(extent * sigma))
    return np.arange(-radius, radius + 1, dtype=np.float64)


def gaussian_1d(sigma, extent=GAUSSIAN_EXTENT):
    """Sampled G, normalised to sum 1 so that smoothing preserves the mean intensity."""
    g = gaussian(sample_points(sigma, extent), sigma)
    return g / g.sum()


def gaussian_d1_1d(sigma, extent=D1_EXTENT):
    """Sampled G'."""
    return gaussian_d1(sample_points(sigma, extent), sigma)


def gaussian_d2_1d(sigma, extent=D2_EXTENT):
    """Sampled G'', shifted to zero mean so that a constant image gives exactly zero response."""
    d2 = gaussian_d2(sample_points(sigma, extent), sigma)
    return d2 - d2.mean()


def convolve_separable(image, kernel_x, kernel_y):
    """Convolve with kernel_x along x (columns) and kernel_y along y (rows, pointing down)."""
    # cv2.sepFilter2D computes correlation; flipping turns it into convolution,
    # which fixes the sign of the odd (first-derivative) kernels.
    flipped_x = np.ascontiguousarray(kernel_x[::-1])
    flipped_y = np.ascontiguousarray(kernel_y[::-1])
    return cv2.sepFilter2D(image, cv2.CV_64F, flipped_x, flipped_y, borderType=BORDER_MODE)
