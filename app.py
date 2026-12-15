import base64
import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from ultralytics import YOLO

app = FastAPI(title="AUTO-VISION // Car Logo HUD")

# Load pre-trained YOLO-World model
model = YOLO("yolov8s-worldv2.pt")

# Short, direct prompts work best for YOLO-World's text encoder
TARGET_CLASSES = [
    "toyota logo",
    "bmw logo",
    "mercedes logo",
    "honda logo",
    "audi logo"
]
model.set_classes(TARGET_CLASSES)

BRAND_INFO = {
    "toyota logo": ("Japan", "Toyota"),
    "bmw logo": ("Germany", "BMW"),
    "mercedes logo": ("Germany", "Mercedes-Benz"),
    "honda logo": ("Japan", "Honda"),
    "audi logo": ("Germany", "Audi")
}

def draw_hud_boxes(img, boxes, model_names):
    annotated = img.copy()
    h_img, w_img = annotated.shape[:2]
    scale = max(0.45, min(w_img, h_img) / 900.0)
    cyan = (238, 211, 34)      # #22d3ee in BGR
    dark_bg = (18, 10, 4)

    for box in boxes:
        cls_id = int(box.cls[0].item())
        raw_label = model_names[cls_id]

        if raw_label not in BRAND_INFO:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        confidence = round(float(box.conf[0].item()) * 100, 1)

        _, clean_name = BRAND_INFO[raw_label]
        label = f"{clean_name.upper()}: {confidence}%"

        # Thin bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), cyan, 1)

        # HUD corner brackets
        corner_len = max(12, int(min(x2 - x1, y2 - y1) * 0.22))
        t = 3
        cv2.line(annotated, (x1, y1), (x1 + corner_len, y1), cyan, t)
        cv2.line(annotated, (x1, y1), (x1, y1 + corner_len), cyan, t)
        cv2.line(annotated, (x2, y1), (x2 - corner_len, y1), cyan, t)
        cv2.line(annotated, (x2, y1), (x2, y1 + corner_len), cyan, t)
        cv2.line(annotated, (x1, y2), (x1 + corner_len, y2), cyan, t)
        cv2.line(annotated, (x1, y2), (x1, y2 - corner_len), cyan, t)
        cv2.line(annotated, (x2, y2), (x2 - corner_len, y2), cyan, t)
        cv2.line(annotated, (x2, y2), (x2, y2 - corner_len), cyan, t)

        # HUD label tag
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        lbl_y1 = max(0, y1 - th - 10)
        lbl_y2 = lbl_y1 + th + 8
        cv2.rectangle(annotated, (x1, lbl_y1), (x1 + tw + 12, lbl_y2), dark_bg, -1)
        cv2.rectangle(annotated, (x1, lbl_y1), (x1 + tw + 12, lbl_y2), cyan, 1)
        cv2.putText(
            annotated,
            label,
            (x1 + 6, lbl_y2 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            cyan,
            1,
            cv2.LINE_AA
        )

    return annotated

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/detect")
async def detect_car_logos(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        np_arr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image uploaded.")

        # Higher resolution (1280) + low threshold (0.01) to catch small grille emblems
        results = model.predict(source=img, conf=0.01, iou=0.45, imgsz=1280, verbose=True)
        result = results[0]

        annotated_img = draw_hud_boxes(img, result.boxes, model.names)
        _, buffer = cv2.imencode(".jpg", annotated_img)
        encoded_image = base64.b64encode(buffer).decode("utf-8")

        detections = []
        logo_counts = {}

        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            raw_label = model.names[cls_id]

            if raw_label not in BRAND_INFO:
                continue

            confidence = round(float(box.conf[0].item()) * 100, 1)
            origin, clean_name = BRAND_INFO[raw_label]

            detections.append({
                "origin": origin,
                "name": clean_name,
                "confidence": confidence
            })
            logo_counts[clean_name] = logo_counts.get(clean_name, 0) + 1

        detections.sort(key=lambda x: x["confidence"], reverse=True)

        return JSONResponse({
            "annotated_image": f"data:image/jpeg;base64,{encoded_image}",
            "total_count": len(detections),
            "logo_summary": logo_counts,
            "detections": detections
        })
    except Exception as e:
        print("DETECTION ERROR:", e)
        return JSONResponse({"error": str(e)}, status_code=500)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
    