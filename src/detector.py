# src/detector.py
import io
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "runs" / "CivicSight" / "weights" / "best.pt"


class RoadDamageDetector:
    def __init__(self, weights=WEIGHTS, conf=0.1):
        self.model = YOLO(str(weights))
        self.conf = conf

    def detect(self, image_bytes):
        # Convert the uploaded bytes to a standard 8-bit RGB image
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        results = self.model.predict(
            image,
            conf=self.conf,
            imgsz=640,
            verbose=False
        )
        result = results[0]

        detections = []
        for box in result.boxes:
            cls_id = int(box.cls[0])
            detections.append({
                "class": self.model.names[cls_id],
                "confidence": round(float(box.conf[0]), 3),
                "bbox": [round(v, 1) for v in box.xyxy[0].tolist()],
            })

        # plot() returns BGR; flip to RGB for Streamlit
        annotated = np.ascontiguousarray(result.plot()[:, :, ::-1])

        return annotated, detections