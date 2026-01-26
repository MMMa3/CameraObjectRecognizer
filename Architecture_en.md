Technical Architecture: Industrial Workpiece Inspection System

1. Overview

This document outlines the architectural transition of the existing industrial camera application from a QR/Barcode recognition tool to a comprehensive workpiece inspection system. The system will identify workpiece types, determine their spatial positions, and calculate quantities in real-time.

2. Core Architecture

The project retains its multi-threaded, signal-based architecture to ensure a responsive UI and high-performance image processing.

2.1 Component Modules

- `camera_app.py` (UI Layer): Updated to display object bounding boxes, class labels, and a quantity statistics table.

- `camera_worker.py` (Processing Layer): Orchestrates the data flow from the Huaray SDK to the AI inference engine.

- `object_recognition.py` (Vision Engine): Replaces `code_recognition.py`. Implements deep learning or classical CV models.

1. Vision Engine (Recognition & Localization)

3.1 Algorithm Selection

Primary Choice: YOLO (v8/26):

- Function: One-stage detector for simultaneous classification (type), localization (bounding boxes), and counting.

- Advantage: High robustness against industrial noise, oil stains, and overlapping parts.

Fallback: OpenCV Contour Analysis:

- Function: For geometrically simple parts on high-contrast backgrounds.

- Advantage: No training required; extremely low latency.

3.2 Output Data Structure

The engine will return a list of dictionaries for each frame:

```python
detections = [
    {
        "class_id": "Bearing_01",
        "confidence": 0.98,
        "bbox": [x1, y1, x2, y2], # Pixel coordinates
        "center": [cx, cy],
        "quantity": 1
    },
    ...
]
```

4. Key Logic Enhancements

4.1 Counting Logic

- Frame-by-Frame Accumulation: Count the number of detected instances in the current frame.

- Processing counter: Count every 10 (or more) images and then call yolo model to process one frame, do not process every frame like now `camera_worker.py` does

- Deduplication: Use the "Async Recognition Queue" from the current `camera_worker.py` to process every Nth frame, ensuring counts are updated without lag.

4.2 Spatial Mapping (Positioning)

- Homography Transformation: Automatically calculate Transformation Matrix H when shot the calibration board 

1. UI/UX Updates

5.1 Enhanced Visualization

- Draw Labels: Update `draw_detections_on_qimage` to draw the class name and confidence score above the bounding box.

- Color Coding: Different workpiece types should have distinct bounding box colors.

5.2 Statistics Dashboard

- Replace current `Recognition Results and Status Log` QBox with Widget `QTableWidget`, put the log only in logging files.

- Columns: 
    | No. | Type | Quantity | Mean Position (X, Y) |
    | --- | ---- | -------- | -------------------- |

- Real-time FPS: Maintain the FPS overlay on the video feed for performance monitoring.

1. Development Pipeline

   1. Data Collection: Use the existing "Save Image" function to collect 500+ samples of workpieces.

   2. Model Training: Label samples and train a YOLO model.

   3. Module Swap: Replace `CodeRecognizer` class with `ObjectDetector` class.

   4. Integration: Update the `detection_signal` to carry the new structured object data.

   5.  Deployment: Package via PyInstaller using the `.spec` configuration optimized for the new AI weights (e.g., `.pt` or `.onnx` files).