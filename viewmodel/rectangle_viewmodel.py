from PyQt6.QtGui import QPixmap
from PyQt6.QtCore import pyqtSignal, QObject
from core.rect_detector import RectangleAngleDetector
import numpy as np

class RectangleDetectorViewModel(QObject):
    frame_updated = pyqtSignal(QPixmap)  # Signal cập nhật ảnh lên UI

    def __init__(self):
        super().__init__()
        # fx, fy = 2.933583319509898e+03, 2.939093248468714e+03
        # cx, cy = 1.244029935060466e+03, 1.067127119055403e+03
        # radial_distortion = [-0.279554804788176, 0.134950961248565]

        # self.detector = RectangleAngleDetector(fx, fy, cx, cy, 
        #                                    radial_distortion)
        self.detector = RectangleAngleDetector()

    def predict(self, frame: np.asarray, threshold: float):
        """ Lấy ảnh từ camera và phát tín hiệu """
        angle, box = self.detector.process_object(frame) # angle, box
        output = {'state': False, 'angle': angle, 'box': box}
        

        if angle != None and abs(angle) < abs(float(threshold)):
            output['state'] = True 
            output = {'state': True, 'angle': angle, 'box': box}
        return output    
    
            
        
        
