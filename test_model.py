from pathlib import Path
from ultralytics import YOLO
from PIL import Image

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "runs" / "CivicSight" / "weights" / "best.pt"
IMAGE = ROOT / "test_images" / "damaged_road.png"  # put one of your test images here

model = YOLO(str(WEIGHTS))
print("Classes:", model.names)

img = Image.open(IMAGE).convert("RGB")
results = model.predict(img, conf=0.01, imgsz=640)

for r in results:
    print("Detections:", len(r.boxes))
    for box in r.boxes:
        cls_id = int(box.cls[0])
        print(model.names[cls_id], round(float(box.conf[0]), 3), box.xyxy[0].tolist())