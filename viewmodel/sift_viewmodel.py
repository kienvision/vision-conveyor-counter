from PyQt6.QtGui import QPixmap
from PyQt6.QtCore import pyqtSignal, QObject
from core.sift_pose_estimator import SiftPoseEstimator
import numpy as np
from utils.result import Result
from dataclasses import dataclass
from utils.logger import logger 

@dataclass
class VisionResult:
    processed_frame: np.array
    result: Result

class SiftViewModel(QObject):
    frame_updated = pyqtSignal(QPixmap)  # Signal cập nhật ảnh lên UI

    def __init__(self):
        super().__init__()
        folder_path = "features"
        
        # fx, fy = 2.933583319509898e+03, 2.939093248468714e+03
        # cx, cy = 1.244029935060466e+03, 1.067127119055403e+03
        # radial_distortion = [-0.279554804788176, 0.134950961248565]
        # tangential_distortion = [0, 0]

        fx, fy = 2485.85861750486, 2488.57377152821
        cx, cy = 1194.07795730459, 980.830209391016
        radial_distortion = [-0.0192550072436384, 0.481298744935031]
        tangential_distortion = [0, 0]
        self.estimator = SiftPoseEstimator(folder_path, fx, fy, cx, cy, 
                                           radial_distortion, tangential_distortion)

    def predict(self, frame: np.asarray, threshold: float):
        """ Lấy ảnh từ camera và phát tín hiệu """
        result = self.estimator.predict(frame)
        
        isSystemNG = True
        angle = result.get("angle", None)
        
        if angle != None: 
            isSystemNG = False if abs(angle) < abs(float(threshold)) else True
        return isSystemNG, result
        

 