"""
Assignment 2 - simple synthetic images for verifying the filters.
"""
import numpy as np


def make_square(size=256, square_size=128):
    """White image with a centred black square, values in [0, 1]."""
    image = np.ones((size, size), dtype=np.float64)
    start = (size - square_size) // 2
    image[start:start + square_size, start:start + square_size] = 0.0
    return image


def make_ramp(size=128, axis=1):
    """Image whose value equals its pixel coordinate along the given axis (slope 1 per pixel)."""
    coordinates = np.arange(size, dtype=np.float64)
    return np.tile(coordinates, (size, 1)) if axis == 1 else np.tile(coordinates[:, None], (1, size))


def make_disk(size=256, radius=8):
    """White image with a black disk of the given radius centred on pixel (size // 2, size // 2)."""
    coordinates = np.arange(size, dtype=np.float64) - size // 2
    distance_squared = coordinates[None, :]**2 + coordinates[:, None]**2
    image = np.ones((size, size), dtype=np.float64)
    image[distance_squared <= radius**2] = 0.0
    return image
