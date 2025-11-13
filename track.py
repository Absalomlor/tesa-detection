import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from sklearn.ensemble import RandomForestRegressor
from joblib import load
from deep_sort_realtime.deepsort_tracker import DeepSort
import random 


def _interpolate_color(color_start, color_end, factor):
    """
    Interpolates color between color_start (factor=0) and color_end (factor=1).
    Colors must be in BGR format (tuples).
    """
    b_start, g_start, r_start = color_start
    b_end, g_end, r_end = color_end
    
    # Calculate color components using linear interpolation
    b = int(b_start + (b_end - b_start) * factor)
    g = int(g_start + (g_end - g_start) * factor)
    r = int(r_start + (r_end - r_start) * factor)
    
    return (b, g, r)

def _get_color(track_id):
    """
    กำหนดสีที่แตกต่างกันและคงที่สำหรับแต่ละ Track ID
    """
    colors = [
        (0, 255, 0),    # แดง (BGR)
        (0, 0, 255),    # เขียว
        (255, 0, 0),    # น้ำเงิน
        (0, 255, 255),  # เหลือง
        (255, 0, 255),  # ชมพู
        (255, 255, 0)   # ฟ้า
    ]
    try:
        # แปลง ID เป็น Integer เพื่อใช้ในการคำนวณ modulo
        track_num = int(track_id)
    except ValueError:
        track_num = 0 
        
    return colors[track_num % len(colors)]

def _draw_annotations(frame, obj_id, lat, lon, alt, x1, y1, x2, y2, color, track_index):
    """
    วาดข้อมูล Tracking และ Prediction บนวิดีโอ (สไตล์ฟอนต์ที่ชัดเจน)
    """
    font = cv2.FONT_HERSHEY_SIMPLEX 
    font_scale_main = 0.8
    font_scale_sub = 0.6
    font_thickness_main = 2
    font_thickness_sub = 1
    padding = 5 
    
    
    # คำนวณตำแหน่ง Y ที่ไม่ซ้อนทับกัน (ใช้ track_index)
    block_height = 100 
    y_offset_group = 30 + (track_index * block_height) 
    
    lines = [
        f"ID: {obj_id}",
        f"Alt: {alt:.2f} m",
        f"Lat: {lat:.6f}",
        f"Lon: {lon:.6f}"
    ]

    current_y = y_offset_group
    
    for i, line in enumerate(lines):
        scale = font_scale_sub if i > 0 else font_scale_main
        thickness = font_thickness_sub if i > 0 else font_thickness_main
        
        (text_w, text_h), baseline = cv2.getTextSize(line, font, scale, thickness)
        
        current_y = current_y + text_h + padding
        
        # วาดข้อความปกติ (ไม่มีพื้นหลัง/เงา)
        cv2.putText(frame, line, 
                    (20, current_y), 
                    font, 
                    scale, 
                    color, 
                    thickness, 
                    cv2.LINE_AA)

    
    bbox_id_text = f"ID:{obj_id}"
    
    bbox_id_x = int(x1)
    bbox_id_y = int(y1) - 10 

    if bbox_id_x < 0: bbox_id_x = 0
    
    # วาดข้อความ ID บน Bounding Box ปกติ
    cv2.putText(frame, bbox_id_text, 
                (bbox_id_x, bbox_id_y), 
                font, font_scale_main, color, font_thickness_main, cv2.LINE_AA)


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

        # YOLO Detection
        results = model.predict(
            frame, conf=0.47, iou=0.45, # ใช้ค่า conf/iou ที่ปรับปรุงแล้ว
            max_det=500, agnostic_nms=True, vid_stride=1,
            verbose=False 
        )
        boxes = results[0].boxes

        detections = []
        
        if boxes is not None and boxes.xyxy is not None and len(boxes.xyxy) > 0:
            for i, box in enumerate(boxes.xyxy):
                x1, y1, x2, y2 = box.tolist()
                
                # clamp ค่าให้อยู่ใน frame
                x1 = max(0, min(x1, frame_width-1))
                y1 = max(0, min(y1, frame_height-1))
                x2 = max(0, min(x2, frame_width-1))
                y2 = max(0, min(y2, frame_height-1))
                
                w = x2 - x1
                h = y2 - y1

                conf = float(boxes.conf[i]) if boxes.conf is not None else 1.0
                
                # ส่ง Bounding box ในรูปแบบ [x, y, w, h]
                detections.append([[x1, y1, w, h], conf])

        # อัปเดต tracker
        tracked_objects = tracker.update_tracks(detections, frame=frame)
        
        annotated_frame = frame.copy()
        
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

            # 1. จัดการสี Track (ใช้ _get_color)
            if obj_id not in track_colors:
                track_colors[obj_id] = _get_color(obj_id)
            
            color = track_colors[obj_id]

            # 2. จัดการ Track History
            if obj_id not in tracks:
                tracks[obj_id] = []
            
            tracks[obj_id].append((center_x, center_y))
            
            # ลบการจำกัดจำนวนจุดออก เพื่อให้เส้นค้างตลอด
            # if len(tracks[obj_id]) > MAX_TRACK_POINTS:
            #     tracks[obj_id].pop(0) 

            # 3. ทำนายตำแหน่ง lat/lon/alt
            X_input = pd.DataFrame([[center_x, center_y, area]], columns=['center_x', 'center_y', 'area'])
            y_pred = rf_loaded.predict(X_input)
            lat, lon, alt = y_pred[0]
            
            # 4. วาดจุดกึ่งกลาง
            cv2.circle(annotated_frame, (center_x, center_y), 4, (0, 255, 255), -1)
            
            pts = tracks[obj_id]
            
            # วาดเส้น Track ด้วย Color Fading (สีจางไปเรื่อยๆ เป็นสีขาว)
            # Factor การจางจะขึ้นอยู่กับอายุของเส้น ยิ่งเก่า (j น้อย) ยิ่งใกล้ 0 (สีขาว)
            for j in range(1, len(pts)):
                # คำนวณ fade_factor:
                # จุดแรกๆ ของเส้นจะมีค่า j/len(pts) ต่ำ (ใกล้ 0) -> สีใกล้ FADE_OUT_COLOR (ขาว)
                # จุดล่าสุดของเส้นจะมีค่า j/len(pts) สูง (ใกล้ 1) -> สีใกล้ color (สีประจำ ID)
                fade_factor = j / len(pts)
                
                # Interpolate สีระหว่าง FADE_OUT_COLOR (สีขาว) กับสีประจำ ID
                line_color = _interpolate_color(FADE_OUT_COLOR, color, fade_factor)
                
                # วาดเส้นด้วยสีที่จางลงและความหนาคงที่
                cv2.line(annotated_frame, pts[j-1], pts[j], line_color, FIXED_LINE_THICKNESS)
                
            # 5. วาด BBox
            cv2.rectangle(annotated_frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 3) 
            
            # 6. วาด Annotations
            _draw_annotations(annotated_frame, obj_id, lat, lon, alt, x1, y1, x2, y2, color, i)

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