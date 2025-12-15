import cv2
import os
import numpy as np
from datetime import datetime
from ultralytics import YOLO
from fastapi import FastAPI

app = FastAPI()

@app.post("/predict")
async def predict():
    return {"status": "ok"}


if __name__ == "__main__":

    video_source = "parking2.mp4"
    target_w = 1280
    target_h = 720

    parking_places = [
        [(154, 154), (213, 173), (170, 296), (104, 280), (147, 156)],
        [(258, 95), (343, 137), (264, 262), (191, 236), (257, 101)],
        [(358, 104), (433, 152), (363, 283), (281, 242), (349, 111)],
        [(455, 103), (537, 129), (465, 255), (391, 223), (453, 108)],
        [(555, 120), (614, 160), (540, 277), (461, 253), (552, 120)],
        [(643, 121), (703, 168), (642, 266), (573, 226), (638, 119)],
        [(717, 129), (787, 182), (709, 301), (641, 265), (715, 134)],
        [(814, 126), (894, 177), (798, 319), (720, 298), (810, 142)],
        [(224, 466), (299, 617), (366, 590), (299, 443), (221, 458)],
        [(818, 309), (878, 337), (977, 176), (915, 126), (817, 301)],
        [(972, 132), (1056, 184), (958, 343), (875, 314), (971, 135)],
        [(757, 484), (841, 646), (902, 620), (834, 479), (761, 482)],
        [(667, 482), (745, 635), (817, 606), (750, 468), (672, 483)],
        [(576, 473), (658, 641), (726, 612), (657, 462), (577, 471)],
        [(513, 482), (570, 635), (643, 604), (574, 465), (508, 477)],
        [(396, 466), (487, 626), (548, 595), (484, 447), (401, 466)],
        [(307, 462), (396, 620), (460, 595), (387, 447), (317, 457)],
    ]

    os.makedirs("shoots", exist_ok=True)
    os.makedirs("records", exist_ok=True)

    model = YOLO("yolov8n.pt")
    vehicle_classes = {"car", "truck", "bus", "motorcycle", "motorbike"}

    def polygon_overlap(poly, bbox):
        poly_np = np.array(poly, np.int32)
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        return cv2.pointPolygonTest(poly_np, (cx, cy), False) >= 0

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print("Ошибка: не могу открыть видео.")
        exit()

    recording = False
    video_writer = None
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (target_w, target_h))
        display = frame.copy()

        results = model(frame, conf=0.35, verbose=False)
        detections = []

        for r in results:
            for box in r.boxes:
                cls_name = model.names[int(box.cls)].lower()
                if cls_name not in vehicle_classes:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                detections.append((x1, y1, x2, y2))
                cv2.rectangle(display, (x1, y1), (x2, y2), (255, 180, 0), 2)

        occupied = []
        for poly in parking_places:
            occupied.append(any(polygon_overlap(poly, d) for d in detections))

        overlay = display.copy()
        for i, poly in enumerate(parking_places):
            color = (0, 0, 255) if occupied[i] else (0, 255, 0)
            cv2.fillPoly(overlay, [np.array(poly, np.int32)], color)

        cv2.addWeighted(overlay, 0.25, display, 0.75, 0, display)

        text = f"Total: {len(parking_places)} | Free: {occupied.count(False)} | Occupied: {occupied.count(True)}"
        cv2.putText(display, text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow("Parking Detection", display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
