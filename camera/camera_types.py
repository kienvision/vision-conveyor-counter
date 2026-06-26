from dataclasses import dataclass
from typing import Optional
import numpy as np
from PyQt6.QtGui import QPixmap

@dataclass
class CameraConnectionDetails:
    camera_status: bool = False
    frame: Optional[np.ndarray] = None
    framePixmap: Optional[QPixmap] = None