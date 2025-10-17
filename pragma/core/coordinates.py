"""Utility functions to convert between Cartesian and homogenous coordinates."""

import numpy as np


def to_homogenous_coordinates(coordinates: np.ndarray) -> np.ndarray:
    """Convert Cartesian to homogenous coordinates.

    Args:
        coordinates (np.ndarray): the Cartesian coordinates (shape: [..., 2])

    Returns:
        np.ndarray: the homogenous coordinates (shape: [..., 3])
    """
    return np.concatenate([coordinates, np.ones((*coordinates.shape[:-1], 1))], axis=-1)


def from_homogenous_coordinates(coordinates: np.ndarray) -> np.ndarray:
    """Convert homogenous to Cartesian coordinates.

    Args:
        coordinates (np.ndarray): the homogenous coordinates (shape: [..., 3])

    Returns:
        np.ndarray: the Cartesian coordinates (shape: [..., 2])
    """
    return coordinates[..., :2] / coordinates[..., 2, np.newaxis]


def transform_camera_to_arm_coordinates(M, x, y):
    """
    Transform a 2D point from the camera coordinate system to the robotic arm coordinate system.

    This function applies an affine transformation matrix to a point (x, y) captured in the camera's
    coordinate space, converting it into the equivalent position in the robot's coordinate frame.
    The transformation accounts for rotation, scaling, translation, and perspective effects defined
    by the matrix `M`.

    Args:
        M (np.ndarray): 2x3 affine transformation matrix mapping camera coordinates to arm coordinates.
        x (float): X-coordinate of the point in the camera frame.
        y (float): Y-coordinate of the point in the camera frame.

    Returns:
        tuple[float, float]: Transformed (x, y) coordinates in the robotic arm's coordinate frame.
    """
    pt = np.array([x, y, 1.0])
    a = np.vstack([M, [0, 0, 1]])
    res = a.dot(pt)

    x = f"{res[0]:.1f}"
    y = f"{res[1]:.1f}"

    return float(x), float(y)
