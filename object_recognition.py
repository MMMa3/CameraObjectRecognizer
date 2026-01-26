#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Object Detection and Classification Module using YOLO-OBB
==========================================================

This module provides object detection, classification, and counting functionality using:
- Ultralytics YOLO-OBB (Oriented Bounding Box) model for detecting objects at various angles
- Supports YOLO26, YOLO11, and YOLOv8 OBB variants

Features:
- Multi-object detection with oriented bounding boxes
- Object classification with class labels and confidence scores
- Real-time object counting per frame
- Visual annotation (rotated bounding boxes with labels)
- Optimized for industrial workpiece inspection

Architecture Notes:
- Replaces code_recognition.py (QR/Barcode detection)
- Outputs detection results compatible with camera_worker.py signal structure
- Supports custom trained models for specific workpiece types
"""

import cv2
import numpy as np
import logging
from typing import List, Dict, Tuple, Optional

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    print("WARNING: Ultralytics not available. Install with: pip install ultralytics")

# Configure module logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Create file handler if not already exists
if not logger.handlers:
    file_handler = logging.FileHandler('object_recognition.log', mode='a')
    file_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

if not ULTRALYTICS_AVAILABLE:
    logger.error("Ultralytics YOLO not available. Object detection disabled.")


class ObjectDetector:
    """
    YOLO-OBB based object detection and classification engine.

    Supports:
    - Oriented bounding box detection (objects at various angles)
    - Multi-class object classification
    - Object counting per frame
    - Confidence filtering

    Output Format:
    - Detections: List of dicts with keys:
        - 'class_id': str - Object class name (e.g., "Bearing_01")
        - 'confidence': float - Detection confidence (0-1)
        - 'bbox': np.array - Oriented bounding box corners [4x2] (x, y)
        - 'center': tuple - Bounding box center (cx, cy)
        - 'angle': float - Rotation angle in degrees
    """

    def __init__(self, model_path: str = "yolo26n-obb.pt", confidence_threshold: float = 0.5):
        """
        Initialize YOLO-OBB detection engine.

        Args:
            model_path: Path to YOLO-OBB model file (.pt)
                       Default: "yolo26n-obb.pt" (pretrained on DOTAv1)

                       TODO: Replace with custom trained model for your workpiece types:
                       - Train on your collected workpiece images
                       - Use format: "best.pt" or "custom_workpiece_model.pt"

            confidence_threshold: Minimum confidence for detections (0-1)
                                 Default: 0.5 (50% confidence)

        Notes:
            - Pretrained models (yolo26n-obb.pt, yolo11n-obb.pt) are trained on DOTAv1 dataset
            - For industrial workpiece detection, you MUST train a custom model
            - See Architecture_en.md Section 6 for data collection and training pipeline
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.model_loaded = False

        # Initialize model
        if ULTRALYTICS_AVAILABLE:
            self._load_model()
        else:
            logger.error("Cannot initialize ObjectDetector: Ultralytics not available")

        # Class name mapping (for pretrained models)
        # TODO: Update this mapping when using custom trained model
        self.class_names = {}  # Will be populated from model.names

        # Statistics tracking
        self.frame_count = 0
        self.total_detections = 0

    def _load_model(self):
        """
        Load YOLO-OBB model from file.

        Attempts to load the specified model file. If the file doesn't exist,
        falls back to downloading pretrained model from Ultralytics.

        TODO: Before deployment, ensure your custom model is available at model_path
        """
        try:
            logger.info(f"Loading YOLO-OBB model from: {self.model_path}")
            self.model = YOLO(self.model_path)
            self.model_loaded = True

            # Extract class names from model
            if hasattr(self.model, 'names'):
                self.class_names = self.model.names
                logger.info(f"Model loaded successfully. Classes: {self.class_names}")
            else:
                logger.warning("Model loaded but class names not available")

        except FileNotFoundError:
            logger.error(f"Model file not found: {self.model_path}")
            logger.info("TODO: Download pretrained model or provide custom trained model")
            logger.info("Download pretrained: YOLO('yolo26n-obb.pt') will auto-download")
            self.model_loaded = False

        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            logger.exception("Model loading error details:")
            self.model_loaded = False

    def detect_objects(self, image: np.ndarray) -> Tuple[List[Dict], Dict[str, int]]:
        """
        Detect and classify objects in image using YOLO-OBB.

        Args:
            image: OpenCV image (numpy array, BGR format)

        Returns:
            tuple: (detections_list, count_dict)
                detections_list: List of detection dicts with keys:
                    - 'class_id': str - Object class name
                    - 'confidence': float - Detection confidence (0-1)
                    - 'bbox': np.array - Oriented bounding box corners [4x2]
                    - 'center': tuple - Box center (cx, cy)
                    - 'angle': float - Rotation angle in degrees

                count_dict: Object counts by class
                    - Key: class name (str)
                    - Value: count (int)

        Example Output:
            detections = [
                {
                    'class_id': 'Bearing_01',
                    'confidence': 0.95,
                    'bbox': np.array([[x1,y1], [x2,y2], [x3,y3], [x4,y4]]),
                    'center': (cx, cy),
                    'angle': 45.0
                },
                ...
            ]

            counts = {'Bearing_01': 3, 'Gear_02': 2}

        Notes:
            - Processes every frame (no frame skipping at this level)
            - Frame skipping is handled by camera_worker.py (every Nth frame)
            - Returns empty list if model not loaded or no detections
        """
        if not self.model_loaded or self.model is None:
            logger.warning("Model not loaded. Returning empty detections.")
            return [], {}

        try:
            self.frame_count += 1

            # Run YOLO-OBB inference
            # TODO: Adjust inference parameters based on performance requirements
            # - imgsz: Input image size (default: 640, larger = more accurate but slower)
            # - conf: Confidence threshold (default: self.confidence_threshold)
            # - device: 'cpu' or 'cuda' for GPU acceleration (requires CUDA setup)
            results = self.model.predict(
                image,
                conf=self.confidence_threshold,
                verbose=False,  # Suppress console output
                # device='cuda',  # TODO: Uncomment for GPU acceleration
            )

            # Parse results
            detections = []
            class_counts = {}

            if len(results) > 0:
                result = results[0]  # Single image result

                # Check if OBB detections exist
                if hasattr(result, 'obb') and result.obb is not None:
                    obb_data = result.obb

                    # Extract OBB information
                    # obb_data structure from Ultralytics:
                    # - xyxyxyxy: Oriented box corners [N, 4, 2]
                    # - conf: Confidence scores [N]
                    # - cls: Class indices [N]
                    # - xywhr: [x_center, y_center, width, height, rotation] [N, 5]

                    if hasattr(obb_data, 'xyxyxyxy') and obb_data.xyxyxyxy is not None:
                        boxes = obb_data.xyxyxyxy.cpu().numpy()  # [N, 4, 2] - 4 corners
                        confidences = obb_data.conf.cpu().numpy()  # [N]
                        class_ids = obb_data.cls.cpu().numpy().astype(int)  # [N]

                        # Get xywhr for angle extraction if available
                        angles = None
                        if hasattr(obb_data, 'xywhr') and obb_data.xywhr is not None:
                            xywhr = obb_data.xywhr.cpu().numpy()  # [N, 5]
                            angles = xywhr[:, 4]  # Rotation angles in radians

                        # Process each detection
                        for i in range(len(boxes)):
                            bbox_corners = boxes[i]  # [4, 2] - four corners
                            confidence = float(confidences[i])
                            class_idx = int(class_ids[i])

                            # Get class name
                            class_name = self.class_names.get(class_idx, f"Class_{class_idx}")

                            # Calculate center point
                            center_x = np.mean(bbox_corners[:, 0])
                            center_y = np.mean(bbox_corners[:, 1])
                            center = (float(center_x), float(center_y))

                            # Get rotation angle (convert radians to degrees)
                            angle = float(np.degrees(angles[i])) if angles is not None else 0.0

                            # Create detection dict
                            detection = {
                                'class_id': class_name,
                                'confidence': confidence,
                                'bbox': bbox_corners.astype(np.int32),  # For drawing
                                'center': center,
                                'angle': angle
                            }

                            detections.append(detection)
                            self.total_detections += 1

                            # Update class counts
                            class_counts[class_name] = class_counts.get(class_name, 0) + 1

                        logger.debug(f"Frame {self.frame_count}: Detected {len(detections)} objects")

                else:
                    logger.debug(f"Frame {self.frame_count}: No OBB data in results")

            return detections, class_counts

        except Exception as e:
            logger.error(f"Detection error: {str(e)}")
            logger.exception("Detection error details:")
            return [], {}

    def get_statistics(self) -> Dict[str, int]:
        """
        Get detection statistics.

        Returns:
            dict: Statistics with keys:
                - 'frames_processed': Total frames processed
                - 'total_detections': Total objects detected across all frames
        """
        return {
            'frames_processed': self.frame_count,
            'total_detections': self.total_detections
        }

    def reset_statistics(self):
        """Reset detection statistics counters."""
        self.frame_count = 0
        self.total_detections = 0
        logger.info("Detection statistics reset")


# ==================== Utility Functions ====================

def draw_obb_on_image(image: np.ndarray, detections: List[Dict],
                      color_map: Optional[Dict[str, Tuple[int, int, int]]] = None) -> np.ndarray:
    """
    Draw oriented bounding boxes with labels on image.

    Args:
        image: OpenCV image (BGR format)
        detections: List of detection dicts from detect_objects()
        color_map: Optional dict mapping class names to BGR colors
                   If None, auto-generates colors based on class name hash

    Returns:
        np.ndarray: Image with drawn bounding boxes and labels

    Notes:
        - Draws oriented bounding boxes (4 corners)
        - Labels show: "ClassName: 95.2%"
        - Different colors for different classes

    TODO: Customize label format and colors for your application
    """
    if not detections:
        return image

    # Create copy to avoid modifying original
    result_image = image.copy()

    # Generate color map if not provided
    if color_map is None:
        color_map = {}

    for detection in detections:
        class_name = detection['class_id']
        confidence = detection['confidence']
        bbox = detection['bbox']  # [4, 2] corners

        # Get or generate color for this class
        if class_name not in color_map:
            # Generate consistent color based on class name hash
            hash_val = hash(class_name)
            color_map[class_name] = (
                (hash_val & 0xFF),
                ((hash_val >> 8) & 0xFF),
                ((hash_val >> 16) & 0xFF)
            )

        color = color_map[class_name]

        # Draw oriented bounding box (4 lines connecting corners)
        pts = bbox.reshape((-1, 1, 2))
        cv2.polylines(result_image, [pts], isClosed=True, color=color, thickness=3)

        # Draw label background and text
        label = f"{class_name}: {confidence*100:.1f}%"

        # Get label size for background rectangle
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        (label_w, label_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

        # Draw label above top-left corner of bbox
        label_x = int(bbox[0][0])
        label_y = int(bbox[0][1]) - 10

        # Draw background rectangle
        cv2.rectangle(
            result_image,
            (label_x, label_y - label_h - baseline),
            (label_x + label_w, label_y),
            color,
            -1  # Filled
        )

        # Draw label text
        cv2.putText(
            result_image,
            label,
            (label_x, label_y - baseline),
            font,
            font_scale,
            (255, 255, 255),  # White text
            thickness
        )

        # Draw center point
        center = detection['center']
        cv2.circle(result_image, (int(center[0]), int(center[1])), 5, color, -1)

    return result_image


# ==================== Testing Code ====================

if __name__ == "__main__":
    """
    Test code for ObjectDetector class.

    TODO: Replace 'test_image.jpg' with your actual test image path
    """
    print("Testing ObjectDetector...")
    print("=" * 60)

    # Test 1: Initialize detector
    print("\nTest 1: Initializing detector...")
    detector = ObjectDetector(model_path="yolo26n-obb.pt", confidence_threshold=0.5)

    if detector.model_loaded:
        print("✓ Model loaded successfully")
        print(f"  Classes: {detector.class_names}")
    else:
        print("✗ Model loading failed")
        print("  TODO: Install ultralytics and download model")
        print("  pip install ultralytics")
        exit(1)

    # Test 2: Load test image
    print("\nTest 2: Loading test image...")
    # TODO: Replace with your test image path
    test_image_path = "test_image.jpg"

    try:
        image = cv2.imread(test_image_path)
        if image is None:
            print(f"✗ Failed to load image: {test_image_path}")
            print("  TODO: Provide a valid test image path")
            exit(1)
        print(f"✓ Image loaded: {image.shape}")
    except Exception as e:
        print(f"✗ Error loading image: {e}")
        exit(1)

    # Test 3: Run detection
    print("\nTest 3: Running detection...")
    detections, counts = detector.detect_objects(image)

    print(f"✓ Detection complete")
    print(f"  Detected {len(detections)} objects")
    print(f"  Class counts: {counts}")

    # Print detailed detection info
    if detections:
        print("\nDetailed Results:")
        for i, det in enumerate(detections):
            print(f"  Object {i+1}:")
            print(f"    Class: {det['class_id']}")
            print(f"    Confidence: {det['confidence']:.2%}")
            print(f"    Center: ({det['center'][0]:.1f}, {det['center'][1]:.1f})")
            print(f"    Angle: {det['angle']:.1f}°")

    # Test 4: Draw results
    print("\nTest 4: Drawing results...")
    result_image = draw_obb_on_image(image, detections)

    # Save result
    output_path = "detection_result.jpg"
    cv2.imwrite(output_path, result_image)
    print(f"✓ Result saved to: {output_path}")

    # Test 5: Statistics
    print("\nTest 5: Statistics...")
    stats = detector.get_statistics()
    print(f"  Frames processed: {stats['frames_processed']}")
    print(f"  Total detections: {stats['total_detections']}")

    print("\n" + "=" * 60)
    print("All tests completed!")
    print("\nNext Steps (TODO):")
    print("1. Collect 500+ images of your workpieces (use Single Capture)")
    print("2. Label images using tools like Roboflow or CVAT")
    print("3. Train custom YOLO-OBB model on your dataset")
    print("4. Replace model_path with your trained model (e.g., 'best.pt')")
    print("5. Update class_names in camera_app.py for display")
