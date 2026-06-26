import numpy as np
from typing import Tuple

def compute_centroid(points: np.ndarray) -> Tuple[float, float]:
    """Compute the centroid of a set of 2D points."""
    points = points.reshape(-1, 2)
    return float(np.mean(points[:, 0])), float(np.mean(points[:, 1]))

def calculate_area(points: np.ndarray) -> int:
    """Calculate the area of a polygon using the Shoelace formula."""
    if points.shape != (4, 2):
        raise ValueError("Points must be a 4x2 array.")
    x, y = points[:, 0], points[:, 1]
    return int(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))