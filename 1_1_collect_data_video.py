import cv2
import mediapipe as mp
import numpy as np
import os
import csv

# --- 輔助函式：計算角度 (與 1_collect_data.py 相同) ---
def calculate_angle(a, b, c):
    a_np = np.array([a.x, a.y]) 
    b_np = np.array([b.x, b.y]) 
    c_np = np.array([c.x, c.y])
    ba = a_np - b_np
    bc = c_np - b_np
    dot_product = np.dot(ba, bc)
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba == 0 or norm_bc == 0:
        return 180.0
    cosine_angle = np.clip(dot_product / (norm_ba * norm_bc), -1.0, 1.0)
    angle = np.arccos(cosine_angle)
    return np.degrees(angle)
# --- 輔助函式結束 ---

# --- 設定 ---
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

LEGS_FILE = 'legs_data.csv'
ARMS_FILE = 'arms_data.csv'

# --- (重要！) 修改特徵：我們為腿部增加 "臀部" 角度，這對深蹲很重要 ---
# 舊的: ['l_knee', 'r_knee', 'l_hip', 'r_hip']
LEGS_FEATURES = ['l_knee', 'r_knee', 'l_hip', 'r_hip', 'l_ankle', 'r_ankle']
ARMS_FEATURES = ['l_elbow', 'r_elbow', 'l_shoulder', 'r_shoulder']

# --- (重要！) 在這裡設定您要處理的影片 ---
# 格式: (影片檔案名稱, 腿部標籤, 手臂標籤)
VIDEO_JOBS = [
    # 基礎動作
    ("standing_arms_down.mov", "Standing", "Arms_Down"),
    ("standing_waving.mov", "Standing", "Waving"),
    ("marching_arms_down.mov", "Marching", "Arms_Down"),
    ("marching_and_waving.mov", "Marching", "Waving"),
    
    # --- 未來擴充範例：新增「深蹲」動作 ---
    ("squatting_arms_down.mov", "Squatting", "Arms_Down"),
    ("squatting_arms_waving.mov", "Squatting", "Waving") # 甚至可以有 "深蹲+揮手"
    # ----------------------------------------
]

# --- (重要！) 設定每隔幾幀儲存一次 ---
FRAME_SKIP = 3 

# --- 初始化 CSV 檔案 (會自動適應新的特徵) ---
def initialize_csv(filename, headers):
    file_exists = os.path.exists(filename)
    # 如果檔案已存在，檢查標頭是否匹配
    if file_exists:
        try:
            with open(filename, mode='r', newline='') as f:
                reader = csv.reader(f)
                existing_headers = next(reader)
                if existing_headers != (headers + ['label']):
                    print(f"警告: {filename} 標頭已變更。將覆蓋舊檔案。")
                    file_exists = False # 標記為不存在，以便覆蓋
        except Exception:
             print(f"警告: 無法讀取 {filename} 標頭。將覆蓋舊檔案。")
             file_exists = False # 標記為不存在，以便覆蓋

    if not file_exists:
        with open(filename, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers + ['label']) # 寫入標頭
            print(f"已建立/覆蓋 {filename}")

initialize_csv(LEGS_FILE, LEGS_FEATURES)
initialize_csv(ARMS_FILE, ARMS_FEATURES)

print("--- 開始批次處理影片數據 ---")
total_saved_count = 0

# --- 主迴圈：處理所有影片工作 ---
for video_file, leg_label, arm_label in VIDEO_JOBS:
    
    print(f"\n[處理中] 影片: '{video_file}' (標籤: {leg_label}, {arm_label})")
    
    cap = cv2.VideoCapture(video_file)
    if not cap.isOpened():
        print(f"警告: 無法開啟影片 {video_file}，已跳過。")
        continue

    frame_count = 0
    saved_count_this_video = 0
    
    while cap.isOpened():
        success, image = cap.read()
        if not success:
            break # 影片結束

        frame_count += 1
        
        if frame_count % FRAME_SKIP != 0:
            continue
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)
        
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            try:
                landmarks = results.pose_landmarks.landmark
                
                # --- 計算所有需要的角度 ---
                left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
                left_knee = landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value]
                left_ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]
                l_knee_angle = calculate_angle(left_hip, left_knee, left_ankle)
                # (新特徵) 腳踝角度
                l_ankle_angle = calculate_angle(left_knee, left_ankle, landmarks[mp_pose.PoseLandmark.LEFT_FOOT_INDEX.value])

                
                right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
                right_knee = landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value]
                right_ankle = landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value]
                r_knee_angle = calculate_angle(right_hip, right_knee, right_ankle)
                # (新特徵) 腳踝角度
                r_ankle_angle = calculate_angle(right_knee, right_ankle, landmarks[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value])
                
                left_shoulder_full = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
                right_shoulder_full = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
                
                l_hip_angle = calculate_angle(left_shoulder_full, left_hip, left_knee)
                r_hip_angle = calculate_angle(right_shoulder_full, right_hip, right_knee)
                
                left_elbow = landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value]
                left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value]
                l_elbow_angle = calculate_angle(left_shoulder_full, left_elbow, left_wrist)
                
                right_elbow = landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value]
                right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value]
                r_elbow_angle = calculate_angle(right_shoulder_full, right_elbow, right_wrist)
                
                l_shoulder_angle = calculate_angle(left_hip, left_shoulder_full, left_elbow)
                r_shoulder_angle = calculate_angle(right_hip, right_shoulder_full, right_elbow)

                # --- 自動儲存邏輯 (使用更新後的特徵) ---
                leg_features = [l_knee_angle, r_knee_angle, l_hip_angle, r_hip_angle, l_ankle_angle, r_ankle_angle]
                arm_features = [l_elbow_angle, r_elbow_angle, l_shoulder_angle, r_shoulder_angle]
                
                # 寫入腿部數據
                with open(LEGS_FILE, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(leg_features + [leg_label])
                
                # 寫入手臂數據
                with open(ARMS_FILE, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(arm_features + [arm_label])
                
                saved_count_this_video += 1

            except Exception as e:
                # print(f"偵測錯誤: {e}")
                pass 

        # 顯示處理中的畫面
        cv2.putText(image, f"Processing: {video_file}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(image, f"Label: {leg_label} / {arm_label}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow('1_1. Batch Collect Data', image)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("使用者手動中斷")
            break

    cap.release()
    print(f"影片 '{video_file}' 處理完畢。共儲存了 {saved_count_this_video} 筆數據。")
    total_saved_count += saved_count_this_video

cv2.destroyAllWindows()
print(f"\n--- 所有影片處理完成 ---")
print(f"總共新增了 {total_saved_count} 筆數據到 CSV 檔案中。")

