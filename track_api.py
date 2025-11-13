import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from sklearn.ensemble import RandomForestRegressor
from joblib import load
from deep_sort_realtime.deepsort_tracker import DeepSort
import random 
import requests 
import time 
import json 
import io 

# Endpoint และ Token สำหรับ API
API_ENDPOINT = "https://tesa-api.crma.dev/api/object-detection/" 
CAMERA_ID = "3344c97c-80c2-454b-8b21-9dee1400f249"
AUTH_TOKEN = "4d13057d-e97f-4f01-852a-73667ed790c1"

# === [MODIFIED POST API FUNCTION] ===
def _post_detection_event(cam_id, frame, objects_array, current_timestamp):
    """
    สร้าง Multipart/Form-Data Request เพื่อส่งไฟล์ภาพ ข้อมูลวัตถุ และ Timestamp ที่ Root Level
    """
    global AUTH_TOKEN, API_ENDPOINT
    
    if not objects_array:
        return 

    # แปลงภาพ OpenCV เป็น JPEG Binary Data
    success, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
    if not success:
        print("ERROR: Could not encode frame to JPEG.")
        return

    # สร้าง In-Memory File Object
    image_bytes = io.BytesIO(buffer.tobytes())
    
    # กำหนดส่วนของไฟล์ (File Part)
    files = {
        'image': ('detection_frame.jpg', image_bytes, 'image/jpeg') 
    }
    
    # 2. จัดการข้อมูลวัตถุ (Data Part)
    data = {
        'objects': json.dumps(objects_array),
        'timestamp': current_timestamp 
    }
    
    # 3. เตรียมการยืนยันตัวตน (ใช้ Header ที่กำหนด)
    headers = {
        "x-camera-token": AUTH_TOKEN 
    }
    
    # 4. ยิง POST Request
    url = f"{API_ENDPOINT}{cam_id}"
    
    try:
        response = requests.post(url, headers=headers, data=data, files=files, timeout=10)
        response.raise_for_status() 
        
        print(f"Successfully posted {len(objects_array)} objects at {current_timestamp}. Status: {response.status_code}")
        
    except requests.exceptions.RequestException as e:
        print(f"ERROR posting data to API: {e}")
        
# ===============================================

# [ORIGINAL HELPER FUNCTIONS - UNCHANGED]
def _interpolate_color(color_start, color_end, factor):
    b_start, g_start, r_start = color_start
    b_end, g_end, r_end = color_end
    b = int(b_start + (b_end - b_start) * factor)
    g = int(g_start + (g_end - g_start) * factor)
    r = int(r_start + (r_end - r_start) * factor)
    return (b, g, r)

def _get_color(track_id):
    colors = [
        (0, 255, 0), (0, 0, 255), (255, 0, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0)
    ]
    try:
        track_num = int(track_id)
    except ValueError:
        track_num = 0 
    return colors[track_num % len(colors)]

def _draw_annotations(frame, obj_id, lat, lon, alt, x1, y1, x2, y2, color, track_index):
    font = cv2.FONT_HERSHEY_SIMPLEX 
    font_scale_main = 0.8
    font_scale_sub = 0.6
    font_thickness_main = 2
    font_thickness_sub = 1
    padding = 5 
    block_height = 100 
    y_offset_group = 30 + (track_index * block_height) 
    lines = [
        f"ID: {obj_id}", f"Alt: {alt:.2f} m", f"Lat: {lat:.6f}", f"Lon: {lon:.6f}"
    ]
    current_y = y_offset_group
    for i, line in enumerate(lines):
        scale = font_scale_sub if i > 0 else font_scale_main
        thickness = font_thickness_sub if i > 0 else font_thickness_main
        (text_w, text_h), baseline = cv2.getTextSize(line, font, scale, thickness)
        current_y = current_y + text_h + padding
        cv2.putText(frame, line, (20, current_y), font, scale, color, thickness, cv2.LINE_AA)
    bbox_id_text = f"ID:{obj_id}"
    bbox_id_x = int(x1)
    bbox_id_y = int(y1) - 10 
    if bbox_id_x < 0: bbox_id_x = 0
    cv2.putText(frame, bbox_id_text, (bbox_id_x, bbox_id_y), font, font_scale_main, color, font_thickness_main, cv2.LINE_AA)
                
# [END ORIGINAL HELPER FUNCTIONS]


# โหลดโมเดล YOLO
model = YOLO("best (2).pt")
# พาธวิดีโอ
video_path = "VIDEOS/P3_VIDEO.mp4" 

try:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video file: {video_path}")
    
    # โหลดไฟล์โมเดล .pkl
    rf_loaded = load("random_forest_model.pkl") 

    # ขนาดวิดีโอจริง
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # VideoWriter Setup
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('output.mp4', fourcc, 30, (frame_width, frame_height))

    # สร้าง tracker ของ DeepSort พร้อม max_age=180
    tracker = DeepSort(max_age=180)

    # เก็บ track points และสีของแต่ละ ID
    tracks = {}
    track_colors = {} 
    
    # กำหนดความหนาของเส้นคงที่
    FIXED_LINE_THICKNESS = 2
    
    # สีขาว (BGR) สำหรับจุดที่จางที่สุด
    FADE_OUT_COLOR = (255, 255, 255) 

    window_name = "YOLO + DeepSort Tracking"

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # คำนวณ Timestamp ณ เฟรมปัจจุบันเพียงครั้งเดียว
        current_timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) 

        # YOLO Detection
        results = model.predict(
            frame, conf=0.47, iou=0.45, max_det=500, agnostic_nms=True, vid_stride=1,
            verbose=False 
        )
        boxes = results[0].boxes

        detections = []
        
        if boxes is not None and boxes.xyxy is not None and len(boxes.xyxy) > 0:
            for i, box in enumerate(boxes.xyxy):
                x1, y1, x2, y2 = box.tolist()
                x1 = max(0, min(x1, frame_width-1))
                y1 = max(0, min(y1, frame_height-1))
                x2 = max(0, min(x2, frame_width-1))
                y2 = max(0, min(y2, frame_height-1))
                w = x2 - x1
                h = y2 - y1
                conf = float(boxes.conf[i]) if boxes.conf is not None else 1.0
                detections.append([[x1, y1, w, h], conf])

        # อัปเดต tracker
        tracked_objects = tracker.update_tracks(detections, frame=frame)
        
        annotated_frame = frame.copy() 
        current_frame_pos = cap.get(cv2.CAP_PROP_POS_FRAMES) 
        objects_to_post = [] 
        
        # Loop สำหรับวาด Track และ Annotation
        for i, obj in enumerate(tracked_objects):
            
            if not obj.is_confirmed():
                continue
            obj_id = obj.track_id
            x1, y1, x2, y2 = obj.to_tlbr() 
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            width = int(x2 - x1)
            height = int(y2 - y1)
            if width <= 0 or height <= 0:
                continue
            area = width * height
            if obj_id not in track_colors:
                track_colors[obj_id] = _get_color(obj_id)
            color = track_colors[obj_id]
            if obj_id not in tracks:
                tracks[obj_id] = []
            tracks[obj_id].append((center_x, center_y))
            
            # 3. ทำนายตำแหน่ง lat/lon/alt
            X_input = pd.DataFrame([[center_x, center_y, area]], columns=['center_x', 'center_y', 'area'])
            y_pred = rf_loaded.predict(X_input)
            lat, lon, alt = y_pred[0]
            
            
            # =======================================================================
            # === [LOGIC: COLLECT DATA FOR POSTING - REVISED SCHEMA] ===
            # =======================================================================
            is_new_detection = len(tracks[obj_id]) == 1
            is_update_frame = current_frame_pos % 30 == 0
            
            if is_new_detection or is_update_frame:
                # รวบรวมข้อมูลของวัตถุตัวนี้ลงใน list (ใช้ชื่อ Field และ Field ที่คาดว่า Server ต้องการ)
                object_data = {
                    "obj_id": str(obj_id), # <<< แก้ไขชื่อ Field
                    "type": "vehicle",     # <<< เพิ่ม Field ที่ขาดไป (ใช้ค่าที่เหมาะสมกับวัตถุที่ตรวจพบ)
                    "lat": float(lat),
                    "lon": float(lon),
                    "alt": float(alt),
                    "objective": "tracking", # <<< เพิ่ม Field ที่ขาดไป
                    "size": "medium",      # <<< เพิ่ม Field ที่ขาดไป
                    "bbox_tlbr": [x1, y1, x2, y2], 
                    "details": {
                        "area": area,
                        "confidence": 0.99 
                    }
                }
                objects_to_post.append(object_data)
            
            # =======================================================================
            
            # 4. วาดจุดกึ่งกลาง
            cv2.circle(annotated_frame, (center_x, center_y), 4, (0, 255, 255), -1)
            
            pts = tracks[obj_id]
            
            # วาดเส้น Track ด้วย Color Fading (สีจางไปเรื่อยๆ เป็นสีขาว)
            for j in range(1, len(pts)):
                fade_factor = j / len(pts)
                line_color = _interpolate_color(FADE_OUT_COLOR, color, fade_factor)
                cv2.line(annotated_frame, pts[j-1], pts[j], line_color, FIXED_LINE_THICKNESS)
                
            # 5. วาด BBox
            cv2.rectangle(annotated_frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 3) 
            
            # 6. วาด Annotations
            _draw_annotations(annotated_frame, obj_id, lat, lon, alt, x1, y1, x2, y2, color, i)

        
        # === [NEW LOGIC: POST THE DATA ONCE PER FRAME] ===
        if objects_to_post:
            _post_detection_event(CAMERA_ID, frame, objects_to_post, current_timestamp) 
        # =================================================

        cv2.imshow(window_name, annotated_frame)
        out.write(annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except Exception as e:
    print(f"An error occurred: {e}")
finally:
    if 'cap' in locals() and cap.isOpened():
        cap.release()
    if 'out' in locals() and out.isOpened():
        out.release()
    cv2.destroyAllWindows()