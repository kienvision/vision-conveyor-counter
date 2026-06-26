import sys, os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional

from utils.logger import setup_logger
from utils.image_processing import undistort_image, resize_image
from core.geometry import compute_centroid
from concurrent.futures import ThreadPoolExecutor

class SiftPoseEstimator:
    """
    A highly optimized class for SIFT-based object detection and pose estimation using BFMatcher.

    This class loads a feature database from a folder of images, preprocesses query images,
    matches features using SIFT and BFMatcher, estimates object pose with homography and solvePnP,
    and visualizes results with coordinate axes and bounding boxes.

    Attributes:
        logger (logging.Logger): Logger instance for tracking processing status.
        sift (cv2.SIFT): SIFT feature detector and descriptor extractor.
        feature_database (dict): Dictionary storing keypoints, descriptors, and shapes for each image.
        n_features (int): Number of valid features loaded into the database.
        camera_matrix (np.ndarray): Camera intrinsic matrix.
        dist_coeffs (np.ndarray): Distortion coefficients.
        crop_coords (np.ndarray): Coordinates for cropping images [x, y, w, h].
        new_camera_matrix (np.ndarray): Optimized camera matrix after undistortion.
        roi (np.ndarray): Region of interest after undistortion.
        object_points (np.ndarray): 3D points defining the object for pose estimation.
        matcher (cv2.BFMatcher): Brute-force matcher for feature matching.
        adjusted_camera_matrix (np.ndarray): Adjusted camera matrix for coordinate transformation.
        inv_adjusted_camera_matrix (np.ndarray): Inverse of the adjusted camera matrix.
    """

    def __init__(self, folder_path: str, fx: float, fy: float, cx: float, cy: float,
                 radial_distortion: List[float], tangential_distortion: List[float]):
        """
        Initialize the SiftPoseEstimator with camera parameters and load feature database.

        Args:
            folder_path (str): Path to the folder containing feature database images.
            fx (float): Focal length in x-direction (pixels).
            fy (float): Focal length in y-direction (pixels).
            cx (float): Principal point x-coordinate (pixels).
            cy (float): Principal point y-coordinate (pixels).
            radial_distortion (List[float]): Radial distortion coefficients [k1, k2].
            tangential_distortion (List[float]): Tangential distortion coefficients [p1, p2].
            max_features (int, optional): Maximum number of SIFT features to detect. Defaults to 500.
        """
        # 📝 Step 1: Set up logging
        self.logger = setup_logger(__name__)

        # 🔧 Step 2: Initialize SIFT with feature limit
        self.sift = cv2.SIFT_create()

        # 🗂️ Step 3: Initialize feature database
        self.feature_database: Dict[str, dict] = {}
        self.n_features: int = 0

        # 📸 Step 4: Define camera intrinsic matrix
        self.camera_matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

        # 🔍 Step 5: Set distortion coefficients
        self.dist_coeffs = np.array(radial_distortion + tangential_distortion, dtype=np.float32)

        # ✂️ Step 6: Define cropping coordinates
        # self.crop_coords = np.array([600, 380, 1200, 1200], dtype=np.int32)  # [x, y, w, h]
        self.crop_coords = np.array([388, 116, 1800, 1600], dtype=np.int32)  # [x, y, w, h]


        # 📏 Step 7: Compute optimized camera matrix and ROI
        image_size = (2590, 1942)  # (width, height)
        self.new_camera_matrix, self.roi = cv2.getOptimalNewCameraMatrix(
            self.camera_matrix, self.dist_coeffs, image_size, 1, image_size
        )
        self.roi = np.array(self.roi, dtype=np.int32)

        # 📍 Step 8: Define object points for pose estimation
        self.object_points = np.array([[0, 0, 0], [80, 0, 0], [80, 62, 0], [0, 62, 0]], dtype=np.float32)

        # ⚙️ Step 9: Initialize BFMatcher
        self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

        # 🔄 Step 10: Precompute adjusted camera matrix and its inverse
        self.adjusted_camera_matrix = self.new_camera_matrix.copy()

        # self.adjusted_camera_matrix[0, 2] = Góc Tọa độ X của Robot  - Tọa độ X để crop ảnh
        # self.adjusted_camera_matrix[1, 2] = Góc Tọa độ Y của Robot - Tọa độ Y để crop ảnh
        # self.adjusted_camera_matrix[0, 2] = 1192.5623 - self.crop_coords[0]
        # self.adjusted_camera_matrix[1, 2] = 1051.9194 - self.crop_coords[1]
        
        
        self.adjusted_camera_matrix[0, 2] = 1192.5623 - self.crop_coords[0]
        self.adjusted_camera_matrix[1, 2] = 1051.9194 - self.crop_coords[1]
        self.inv_adjusted_camera_matrix = np.linalg.inv(self.adjusted_camera_matrix)

        # 📥 Step 11: Load feature database
        self.folder_path = folder_path
        self._load_features_parallel()
        
        # ✅ Step 12: Log successful initialization
        self.logger.info(f"SiftPoseEstimator initialized successfully with {self.n_features} features from '{folder_path}'")


    def _load_features_parallel(self) -> None:
        """
        Load images from a folder and extract SIFT features in parallel.

        Args:
            folder_path (str): Path to the folder containing feature images.

        Raises:
            ValueError: If no valid features are extracted from the database.
        """
        # 📂 Step 1: Gather image paths
        image_paths = [os.path.join(self.folder_path, f) for f in os.listdir(self.folder_path)
                       if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))]

        def process_image(path: str) -> Tuple[str, Optional[dict]]:
            """Helper function to process a single image."""
            # 🖼️ Step 1: Read image in grayscale
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                return os.path.basename(path), None
            
            # 🔍 Step 2: Extract SIFT keypoints and descriptors
            keypoints, descriptors = self.sift.detectAndCompute(img, None)
            if descriptors is None:
                return os.path.basename(path), None
            
            # 📦 Step 3: Return image name and feature data
            return os.path.splitext(os.path.basename(path))[0], {
                'keypoints': keypoints, 'descriptors': descriptors, 'shape': img.shape[:2]
            }

        if image_paths:
            # ⚡ Step 2: Process images in parallel
            with ThreadPoolExecutor() as executor:
                results = list(executor.map(process_image, image_paths))

            # 📚 Step 3: Build feature database
            all_descriptors = []
            for name, data in results:
                if data:
                    self.feature_database[name] = data
                    all_descriptors.append(data['descriptors'])
                    self.n_features += 1
                else:
                    self.logger.warning(f"Skipping invalid image: {name}")

            # 🚫 Step 4: Check if database is empty
            if not all_descriptors:
                raise ValueError("No valid features extracted from database.")

            # 🗃️ Step 5: Create class name dictionary and combine descriptors
            self.class_name_dict = dict(enumerate(self.feature_database.keys()))
            self.feature_database['all_descriptors'] = np.vstack(all_descriptors)
            self.features_index = np.cumsum([0] + [d.shape[0] for d in all_descriptors], dtype=np.int32)

    def _find_source_array(self, row_indices: np.ndarray) -> np.ndarray:
        """
        Vectorized lookup to find source array indices for descriptor rows.

        Args:
            row_indices (np.ndarray): Array of descriptor row indices.

        Returns:
            np.ndarray: Array of source indices corresponding to each row.
        """
        # 🔍 Step 1: Perform vectorized search
        return np.searchsorted(self.features_index, row_indices, side='right') - 1

    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
        """
        Preprocess an image by undistorting and cropping.

        Args:
            image (np.ndarray): Input image to preprocess.

        Returns:
            Tuple[np.ndarray, Tuple[int, int]]: Preprocessed image and its shape (height, width).
        """
        # 🌐 Step 1: Undistort the image
        undistorted = undistort_image(image, self.camera_matrix, self.dist_coeffs, self.new_camera_matrix)

        # 📐 Step 2: Extract ROI
        x, y, w, h = self.roi
        roi_image = undistorted[y:y+h, x:x+w]

        # ✂️ Step 3: Crop the image
        cropped = roi_image[self.crop_coords[1]:self.crop_coords[1] + self.crop_coords[3],
                           self.crop_coords[0]:self.crop_coords[0] + self.crop_coords[2]]
        # cropped = roi_image
        
        # 📏 Step 4: Return cropped image and shape
        return cropped, cropped.shape[:2]

    def predict(self, query_image: np.ndarray) -> Dict[str, any]:
        """
        Predict object class and pose using SIFT feature matching and pose estimation.

        Args:
            query_image (np.ndarray): Input query image to process.

        Returns:
            Dict[str, any]: Dictionary containing preprocessed image, angle, camera position,
                            class name, and visualization parameters (if successful).
        """
        # 🖌️ Step 1: Preprocess the query image
        preprocessed, ori_shape = self.preprocess(query_image)

        # 📏 Step 2: Resize the preprocessed image
        resized = resize_image(preprocessed)
        scale = np.array([ori_shape[0] / resized.shape[0], ori_shape[1] / resized.shape[1]], dtype=np.float32)

        try: 
            # 🔍 Step 3: Extract SIFT features from query image
            query_keypoints, query_descriptors = self.sift.detectAndCompute(resized, None)
            if query_descriptors is None or query_descriptors.size == 0:
                return {'preprocess_image': resized, 'visualise': None, 'class_name': ""}

            # ⚖️ Step 4: Match features using BFMatcher
            matches = self.matcher.knnMatch(self.feature_database['all_descriptors'], query_descriptors, k=2)
            good_matches = [m[0] for m in matches if m[0].distance < 0.8 * m[1].distance]

            # 🚫 Step 5: Check if enough good matches exist
            if len(good_matches) <= 10:
                return {'preprocess_image': resized, 'visualise': None, 'class_name': ""}

            # 📊 Step 6: Group matches by source array
            query_indices = np.array([m.queryIdx for m in good_matches], dtype=np.int32)
            source_arrays = self._find_source_array(query_indices)
            best_idx = np.argmax(np.bincount(source_arrays, minlength=self.n_features))
            class_name = self.class_name_dict[best_idx]
            mask = source_arrays == best_idx
            choosen_matches = [m for m, keep in zip(good_matches, mask) if keep]

            # 📍 Step 7: Compute homography points
            choosen_keypoints = self.feature_database[class_name]['keypoints']
            pts1 = np.float32([choosen_keypoints[m.queryIdx - self.features_index[best_idx]].pt
                            for m in choosen_matches])
            pts2 = np.float32([query_keypoints[m.trainIdx].pt for m in choosen_matches])

            # 🌍 Step 8: Estimate homography
            H, _ = cv2.findHomography(pts1, pts2, cv2.RANSAC, ransacReprojThreshold=3.0)
            if H is None:
                return {'preprocess_image': resized, 'visualise': None, 'class_name': ""}

            # 📐 Step 9: Project object points
            projected_points = cv2.perspectiveTransform(self.object_points[:, :2].reshape(-1, 1, 2), H).squeeze()

            # 🔧 Step 10: Estimate pose with solvePnP
            success, rvec, tvec = cv2.solvePnP(self.object_points, projected_points,
                                            self.new_camera_matrix, self.dist_coeffs)
            if not success:
                return {'preprocess_image': resized, 'visualise': None, 'class_name': ""}

            # 🔄 Step 11: Compute yaw angle
            rotation_matrix, _ = cv2.Rodrigues(rvec)
            yaw = np.degrees(np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0]))

            # 🟥 Step 12: Transform object corners
            h, w = self.feature_database[class_name]['shape']
            corners = np.float32([[0, 0], [0, h], [w, h], [w, 0]]).reshape(-1, 1, 2)
            transformed_corners = cv2.perspectiveTransform(corners, H).reshape(4, 2)
            # 📏 Step 13: Check area constraint
            if cv2.contourArea(transformed_corners) < 90000:
                return {'preprocess_image': resized, 'visualise': None, 'class_name': ""}

            # 📍 Step 14: Compute centroid and scale
            center_x, center_y = compute_centroid(transformed_corners)
            center_scaled = np.array([center_x, center_y], dtype=np.float32) * scale

            # 🌐 Step 15: Compute camera coordinates
            Z_c = 1850.0
            pixel_center = np.array([center_scaled[0], center_scaled[1], 1], dtype=np.float32)
            P_camera = Z_c * (self.inv_adjusted_camera_matrix @ pixel_center)
            P_camera[1] *= -1

            # 📏 Step 16: Project coordinate axes
            axis = np.float32([[80, 0, 0], [0, 62, 0], [0, 0, -62], [0, 0, 0]])
            image_points, _ = cv2.projectPoints(axis, rvec, tvec, self.new_camera_matrix, self.dist_coeffs)

            # 📍 Step 17: Compute origin points
            x_origin, y_origin = (self.adjusted_camera_matrix[[0, 1], 2] / scale).astype(np.int32)
        except:
            return {'preprocess_image': resized, 'visualise': None, 'class_name': ""}
        
        # 🎉 Step 18: Return prediction result
        return {
            'preprocess_image': resized,
            'angle': int(yaw),
            'P_camera': P_camera.astype(int),
            'class_name': class_name,
            'visualise': {
                'image_points': image_points,
                'x_origin': x_origin,
                'y_origin': y_origin,
                'transformed_corners': transformed_corners,
                'center': (center_x, center_y)
            }
        }

    def visualize(self, result: Dict[str, any]) -> np.ndarray:
        """
        Visualize prediction results by drawing axes, origin, centroid, and bounding box.

        Args:
            result (Dict[str, any]): Prediction result containing image and visualization parameters.

        Returns:
            np.ndarray: Annotated image with visualization elements.
        """
        # 🎨 Step 1: Convert image to RGB
        image = cv2.cvtColor(result['preprocess_image'], cv2.COLOR_GRAY2RGB)

        vis_params = result.get('visualise')

        # 🚫 Step 2: Return if no visualization parameters
        if not vis_params:
            return image

        # 📍 Step 3: Prepare points for drawing axes
        points = vis_params['image_points'].ravel().astype(np.int32)
        lines = [(points[6:8], points[0:2], (0, 0, 255)),  # X-axis (red)
                 (points[6:8], points[2:4], (0, 255, 0)),  # Y-axis (green)
                 (points[6:8], points[4:6], (255, 0, 0))]  # Z-axis (blue)

        # ✏️ Step 4: Draw coordinate axes
        for start, end, color in lines:
            cv2.line(image, tuple(start), tuple(end), color, 3)

        # 🔴 Step 5: Draw origin point
        cv2.circle(image, (vis_params['x_origin'], vis_params['y_origin']), 5, (255, 255, 255), -1)

        # 🟢 Step 6: Draw centroid point
        center = tuple(map(int, vis_params['center']))
        cv2.circle(image, center, 5, (0, 255, 0), -1)

        # 📏 Step 7: Draw reference lines
        # cv2.line(image, (vis_params['x_origin'], 0), (vis_params['x_origin'], image.shape[0]), (255, 255, 255), 1)
        # cv2.line(image, (0, vis_params['y_origin']), (image.shape[1], vis_params['y_origin']), (255, 255, 255), 1)

        # ✍️ Step 8: Add coordinate and angle text
        # x, y = result['P_camera'][:2]
        # text = f"({x}, {y}, {result['angle']} degree)"
        text = f"({result['angle']} degree)"
        cv2.putText(image, text, (center[0] + 10, center[1] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)

        # 🟥 Step 9: Draw bounding box
        cv2.polylines(image, [vis_params['transformed_corners'].astype(np.int32)], True, (0, 255, 0), 1)

        # 🎉 Step 10: Return annotated image
        return image

if __name__ == "__main__":
    import time 
    folder_path = "features"
    fx, fy = 2485.85861750486, 2488.57377152821
    cx, cy = 1194.07795730459, 980.830209391016
    radial_distortion = [-0.0192550072436384, 0.481298744935031]
    tangential_distortion = [0, 0]
    
    # fx, fy = 2.933583319509898e+03, 2.939093248468714e+03
    # cx, cy = 1.244029935060466e+03, 1.067127119055403e+03
    # radial_distortion = [-0.279554804788176, 0.134950961248565]
    # tangential_distortion = [0, 0]

    estimator = SiftPoseEstimator(folder_path, fx, fy, cx, cy, radial_distortion, tangential_distortion)

    query_image = cv2.imread("f1.jpg", cv2.IMREAD_GRAYSCALE)

    start_time = time.time()
    result = estimator.predict(query_image)
    vis_image = estimator.visualize(result)
    print(time.time() - start_time)
    cv2.imshow("name", vis_image)
    cv2.waitKey(0)

