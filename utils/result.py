from dataclasses import dataclass, field
import numpy as np
import cv2
from typing import List, TypedDict, Dict, ClassVar

# Define the structure of a detection
class Detection(TypedDict):
    box: List[int]  # [x, y, w, h]
    score: float
    class_id: int

@dataclass(frozen=True)
class Result:
    """
    Represents the output of an image processing pipeline with detection results.

    Attributes:
        input_image (np.ndarray): The original input image as a numpy array.
        detections (List[Detection]): List of detected objects with bounding boxes, scores, and class IDs.
        is_ng (bool): Indicates if the result is "Not Good" (NG). Defaults to False.
    """
    # Class-level attributes for tracking statistics
    class_names: ClassVar[Dict[int, str]] = {}
    total: ClassVar[int] = 0
    ng: ClassVar[int] = 0
    success_rate: ClassVar[float] = 0.0

    # Instance attributes
    input_image: np.ndarray
    detections: List[Detection] = field(default_factory=list)
    is_ng: bool = False

    def __post_init__(self) -> None:
        """
        Updates class-level statistics each time a new instance is created.
        """
        # 📊 Step 1: Increment total count
        Result.total += 1
        # 🚨 Step 2: Increment NG count if applicable
        if self.is_ng:
            Result.ng += 1
        # ✅ Step 3: Update success rate
        Result.success_rate = (Result.total - Result.ng) / Result.total

    @property
    def processed_image(self) -> np.ndarray:
        """
        Generates an image with bounding boxes and labels drawn over detected objects.

        Returns:
            np.ndarray: The input image with annotations, or the original image if no detections.
        """
        # 🚫 Step 1: Check for no detections or empty image
        if not self.detections or self.input_image.size == 0:
            return self.input_image.copy()  # Return a copy to avoid modifying the original

        # 🖼️ Step 2: Create a copy of the input image
        img = self.input_image.copy()

        # 📏 Step 3: Calculate dynamic line width and font settings
        lw = max(round(sum(img.shape[:2]) / 2 * 0.003), 2)  # Use height + width only
        tf = max(lw - 1, 1)  # Font thickness
        sf = lw / 3  # Font scale
        font = cv2.FONT_HERSHEY_SIMPLEX
        box_color = (0, 255, 0)  # Green for boxes
        text_bg_color = (0, 255, 0)  # Green background for text
        text_color = (0, 0, 0)  # Black text

        # 🔄 Step 4: Iterate through detections
        for det in self.detections:
            try:
                # 🔍 Step 5: Extract detection details
                x, y, w, h = det["box"]
                score = det["score"]
                class_id = det["class_id"]
                label = self.class_names.get(class_id, f"ID: {class_id}")

                # ✅ Step 6: Validate bounding box coordinates
                if w <= 0 or h <= 0 or x < 0 or y < 0:
                    continue  # Skip invalid boxes

                # ✂️ Step 7: Clamp coordinates to image bounds
                x_end = min(x + w, img.shape[1])
                y_end = min(y + h, img.shape[0])
                x = max(x, 0)
                y = max(y, 0)

                # 🟥 Step 8: Draw bounding box
                cv2.rectangle(img, (x, y), (x_end, y_end), box_color, lw)

                # ✍️ Step 9: Prepare label text
                text = f"{label}: {score:.2f}"
                text_size, _ = cv2.getTextSize(text, font, sf, tf)

                # 📍 Step 10: Calculate text position
                text_x = x + max((w - text_size[0]) // 2, 0)  # Center horizontally
                text_y = y - 5 if y - text_size[1] - 5 > 0 else y_end + text_size[1] + 5

                # 🟩 Step 11: Draw text background rectangle
                rect_x1, rect_y1 = text_x - 2, text_y - text_size[1] - 2
                rect_x2, rect_y2 = text_x + text_size[0] + 2, text_y + 2
                cv2.rectangle(img, (rect_x1, rect_y1), (rect_x2, rect_y2), text_bg_color, -1)

                # 🖋️ Step 12: Draw text
                cv2.putText(img, text, (text_x, text_y), font, sf, text_color, tf, cv2.LINE_AA)

            except (KeyError, TypeError, ValueError) as e:
                # 🚨 Step 13: Skip malformed detections
                continue

        # 🎉 Step 14: Return the annotated image
        return img

# Example usage
if __name__ == "__main__":
    # Mock data
    img = np.zeros((480, 640, 3), dtype=np.uint8)  # Black 640x480 image
    Result.class_names = {0: "Cat", 1: "Dog"}
    detections = [
        {"box": [100, 100, 200, 150], "score": 0.95, "class_id": 0},
        {"box": [350, 200, 150, 100], "score": 0.87, "class_id": 1}
    ]
    result = Result(input_image=img, detections=detections)
    result1 = Result(input_image=img, detections=detections)
    annotated_img = result.processed_image

    result = Result(input_image=img, detections=[], is_ng=True)
    cv2.imshow("Result", annotated_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    print(f"Total: {Result.total}, NG: {Result.ng}, Success Rate: {Result.success_rate:.2%}")