import cv2
import numpy as np
import os 
from typing import Tuple, Dict
from PyQt6.QtGui import QImage, QPixmap


def undistort_image(image: np.ndarray, camera_matrix: np.ndarray, dist_coeffs: np.ndarray, 
                    new_camera_matrix: np.ndarray) -> np.ndarray:
    """Undistort an image using camera calibration parameters.

    Args:
        image (np.ndarray): Input image (grayscale or BGR).
        camera_matrix (np.ndarray): 3x3 camera intrinsic matrix.
        dist_coeffs (np.ndarray): Distortion coefficients.
        new_camera_matrix (np.ndarray): New 3x3 camera matrix for undistortion.

    Returns:
        np.ndarray: Undistorted grayscale image.
    """
    # Convert to grayscale only if BGR, avoiding shape check if already grayscale
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.undistort(image, camera_matrix, dist_coeffs, None, new_camera_matrix)


def crop_image(image: np.ndarray, crop_coords: Dict[str, int]) -> np.ndarray:
    """Crop an image using provided coordinates.

    Args:
        image (np.ndarray): Input image.
        crop_coords (dict): Dictionary with 'x', 'y', 'w', 'h' keys for crop coordinates.

    Returns:
        np.ndarray: Cropped image.
    """
    x, y, width, height = (crop_coords[key] for key in ('x', 'y', 'w', 'h'))
    return image[y:y + height, x:x + width]


def resize_image(image: np.ndarray, target_size: Tuple[int, int] = (640, 640)) -> np.ndarray:
    """Resize an image with aspect ratio preservation and padding.

    Args:
        image (np.ndarray): Input image (grayscale or BGR).
        target_size (Tuple[int, int], optional): Target (height, width). Defaults to (640, 640).

    Returns:
        np.ndarray: Resized and padded image.
    """
    orig_height, orig_width = image.shape[:2]
    target_height, target_width = target_size

    # Calculate scaling ratio and new dimensions
    scale = min(target_height / orig_height, target_width / orig_width)
    new_width = int(orig_width * scale + 0.5)  # Faster than round()
    new_height = int(orig_height * scale + 0.5)

    # Resize only if dimensions differ
    if (new_width, new_height) != (orig_width, orig_height):
        resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image

    # Calculate padding
    pad_top = (target_height - new_height) // 2
    pad_bottom = target_height - new_height - pad_top
    pad_left = (target_width - new_width) // 2
    pad_right = target_width - new_width - pad_left

    # Apply padding efficiently
    return cv2.copyMakeBorder(
        resized, pad_top, pad_bottom, pad_left, pad_right, 
        cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )


def convert_frame_to_pixmap(frame: np.ndarray) -> QPixmap:
    """Convert an OpenCV frame to a QPixmap for Qt display.

    Args:
        frame (np.ndarray): Input frame (grayscale or BGR).

    Returns:
        QPixmap: Converted frame as a QPixmap.

    Raises:
        ValueError: If frame format is unsupported.
    """
    height, width = frame.shape[:2]
    if frame.ndim == 2:  # Grayscale
        bytes_per_line = width
        q_image = QImage(frame.data, width, height, bytes_per_line, QImage.Format.Format_Grayscale8)
    elif frame.ndim == 3 and frame.shape[2] == 3:  # BGR
        # frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb = frame
        bytes_per_line = width * 3
        q_image = QImage(frame_rgb.data, width, height, bytes_per_line, QImage.Format.Format_RGB888)
    else:
        raise ValueError(f"Unsupported frame format: {frame.shape}")
    return QPixmap.fromImage(q_image)


def save_image(image: np.ndarray, save_folder: str, date: str, time: str) -> None:

    # Construct paths for original and processed images
    root = os.path.join("D:\VISION", save_folder, date) 
    os.makedirs(root, exist_ok=True)
    time = time.replace(":","_")
    save_path = os.path.join(root, f"{time}.jpg")
    cv2.imwrite(save_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
