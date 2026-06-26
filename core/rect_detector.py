import cv2
import numpy as np
from typing import Tuple, Optional

class RectangleAngleDetector:
    def __init__(self, fx=2.776579359628857e+03, fy=2.778271228402340e+03, 
                 cx=1.263993009292576e+03, cy=1.017341942502531e+03, 
                 dist_coeffs=np.array([-0.277648821493193, 0.172786217465474, 0, 0]), roi=[]):
        """Khởi tạo với các tham số camera."""
        self.camera_matrix = np.array([[fx, 0, cx],
                                       [0, fy, cy],
                                       [0,  0,  1]])
        self.dist_coeffs = np.array(dist_coeffs)
        self.roi = roi

    def preprocess_for_glare(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Advanced preprocessing to handle glare and uneven lighting"""
        # 1. Convert to LAB
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        # 2. CLAHE on L channel
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        l_clahe = clahe.apply(l)

        # 3. Merge enhanced L back to LAB
        lab_enhanced = cv2.merge([l_clahe, a, b])
        enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

        # 4. Convert to grayscale
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)

        # 7. Morphology để làm sạch nhiễu còn sót
        kernel = np.ones((2,2), np.uint8)
        gray_processed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)

        return gray_processed, enhanced
    

    def remove_glare_combined(self, image):
        """
        Phương pháp 3: Kết hợp nhiều kỹ thuật
        """
        
        result = image.copy()
        # Bước 1: Phát hiện vùng chói bằng multiple thresholds
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Threshold trên grayscale
        mask1 = (gray > 235).astype(np.uint8)
        
        # Threshold trên saturation (vùng chói thường có saturation thấp)
        mask2 = (hsv[:, :, 1] < 30).astype(np.uint8)
        
        # Threshold trên value channel
        mask3 = (hsv[:, :, 2] > 220).astype(np.uint8)
        
        # Kết hợp các mask
        combined_mask = cv2.bitwise_and(mask1, mask2)
        combined_mask = cv2.bitwise_or(combined_mask, mask3)
        
        # Làm sạch mask
        kernel = np.ones((3, 3), np.uint8)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        
        # Bước 2: Xử lý từng vùng chói
        # Sử dụng inpainting với thuật toán Navier-Stokes
        result = cv2.inpaint(result, combined_mask, 8, cv2.INPAINT_TELEA)

        # Bước 3: Làm mịn kết quả
        result = cv2.bilateralFilter(result, 15, 75, 75)
        result = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)

        return result


    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
        """
        Preprocess an image by undistorting and cropping.
        Returns the preprocessed grayscale image ready for rectangle detection.
        """
        # Step 1: Apply glare preprocessing
        gray_processed = self.remove_glare_combined(image)

        # Step 2: Undistort the PROCESSED grayscale image
        undistorted_image = cv2.undistort(gray_processed, self.camera_matrix, self.dist_coeffs)
        
        # Step 3: Extract ROI if specified
        if self.roi:
            x, y, w, h = self.roi
            undistorted_image = undistorted_image[y:y+h, x:x+w]
        
        return undistorted_image

    def create_robust_edges(self, image: np.ndarray) -> np.ndarray:
        """
        Create robust edge map using multiple strategies for glare resistance
        """

        blurred = cv2.GaussianBlur(image, (5, 5), sigmaX=1, sigmaY=1)  # nhẹ thôi
        # Multi-scale edge detection (more robust than single Canny)
        edges1 = cv2.Canny(blurred, 30, 100)
        edges2 = cv2.Canny(blurred, 50, 150)
        edges3 = cv2.Canny(blurred, 100, 200)
        edges_combined = cv2.bitwise_or(edges1, cv2.bitwise_or(edges2, edges3))

        
        # Filter small components in Canny edges
        num_labels_canny, labels_canny, stats_canny, _ = cv2.connectedComponentsWithStats(
            edges_combined, connectivity=8
        )
        min_area_canny =  1000  # Lower for Canny (less noisy)
        filtered_canny = np.zeros_like(edges_combined)
        for i in range(1, num_labels_canny):
            if stats_canny[i, cv2.CC_STAT_AREA] >= min_area_canny:
                filtered_canny[labels_canny == i] = 255


        # Adaptive threshold for areas where edge detection fails
        adaptive_thresh = cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 15, 5
        )
        
        # Clean adaptive threshold with morphology
        kernel = np.ones((3, 3), np.uint8)
        adaptive_thresh = cv2.morphologyEx(adaptive_thresh, cv2.MORPH_OPEN, kernel, iterations=4)

        # Connected component analysis to remove small regions
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            cv2.bitwise_not(adaptive_thresh), connectivity=8
        )
        min_area = 1000  # Minimum area threshold for components (adjust based on image resolution)
        filtered = np.zeros_like(adaptive_thresh)

        for i in range(1, num_labels):  # Skip background (label 0)
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                filtered[labels == i] = 255

        # Invert adaptive threshold to get edges
        # adaptive_edges = cv2.bitwise_not(filtered)

        # Combine all edge detection methods
        final_edges = cv2.bitwise_or(filtered_canny, filtered)
        
        # Morphological operations to connect broken edges
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        final_edges = cv2.morphologyEx(final_edges, cv2.MORPH_DILATE, kernel)
        
        return final_edges

    def detect_rect(self, image: np.ndarray) -> Tuple[Optional[float], Optional[np.ndarray]]:
        """
        Detect rectangle angle using robust edge detection optimized for glare
        """
        # Create robust edge map instead of simple Canny
        edges = self.create_robust_edges(image)
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None, None
        

        # Find largest contour by area
        largest_cnt = max(contours, key=cv2.contourArea)
        
        # Check if contour is large enough
        area = cv2.contourArea(largest_cnt)
        if area < 10e4:  # Adjust thres
            return None, None
        
        # Get minimum area rectangle
        rect = cv2.minAreaRect(largest_cnt)
        center, (w, h), angle = rect

        
        if w < h:
            angle = angle + 90
        if angle > 90:
            angle -= 180

        if angle in range(89,91):
            angle-= 90
        if -91 <angle < -89: 
            angle += 90
        
        # Get corner points
        box = cv2.boxPoints(rect)
        box = np.intp(box)
        
        return angle, box

    def process_image(self, image: np.ndarray) -> Tuple[Optional[float], Optional[np.ndarray], np.ndarray]:
        """
        Full pipeline: preprocess -> detect rectangle
        """
        # Preprocess image
        processed_image, shape = self.preprocess(image)
        
        # Detect rectangle
        angle, box = self.detect_rect(processed_image)
        
        return angle, box, processed_image

    def visualize(self, img, visionResult, label="Angle"):
        """Vẽ hình chữ nhật và hiển thị góc lên ảnh."""
        angle, box = visionResult[0], visionResult[1]
        
        if angle is None:
            return img

        # vis = cv2.cvtColor(img.copy(), cv2.COLOR_BGR2RGB)  # Convert to RGB before drawing
        vis = img.copy()
        cv2.drawContours(vis, [box], 0, (0, 255, 0), 2)
        center = tuple(np.mean(box, axis=0).astype(int))

        text = f"{label}: {angle:.2f}"
        color = (0, 165, 255)
        cv2.putText(vis, text, (center[0] - 50, center[1]), 
                    cv2.FONT_HERSHEY_SIMPLEX, 4, color, 4)
        return vis
    
    def process_object(self, image):
        """Xử lý ảnh: phát hiện góc trước và sau khi undistort."""  
        image = self.preprocess(image)
        angle, box = self.detect_rect(image)
        return angle, box

# ==== Sử dụng class ====
if __name__ == "__main__":
    detector = RectangleAngleDetector()
    # visionResult = {}
    # img = cv2.imread("./NG/10_00_57.jpg")
    # image = detector.preprocess(img)

    # angle, box = detector.detect_rect(image)
    # visionResult[0], visionResult[1] = angle, box
    # import matplotlib.pyplot as plt
    # visual_image = cv2.cvtColor(detector.visualize(img, visionResult), cv2.COLOR_BGR2RGB)
    # plt.imshow(visual_image)
    # plt.axis('off')  # Hide axes for a cleaner view
    # plt.show()

    import os
    import matplotlib.pyplot as plt
    folder_path = "NG"
    jpg_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.lower().endswith('.bmp') or f.lower().endswith('.jpg')]
    print(jpg_files)
    ng = 0
    for file in jpg_files:
        image = cv2.imread(file)
        if image is not None:
            # Try primary method
            angle, box, processed = detector.process_image(image)
            
            if angle is not None:
                print(f"Detected rectangle angle: {angle:.2f}°")
                
                # Visualize result
                result_img = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
                if box is not None:
                    cv2.drawContours(result_img, [box], 0, (0, 255, 0), 2)
                    
                    # Draw angle text
                    center = np.mean(box, axis=0).astype(int)
                    cv2.putText(result_img, f'Angle: {angle:.1f}°', 
                            (center[0]-50, center[1]-20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

               
                # plt.imshow(result_img)
                # plt.axis('off')  # Hide axes for a cleaner view
                # plt.show()

            else:
                ng += 1
                print(f"No rectangle detected: {file}")
        # print(file)
        # break
    print(ng)