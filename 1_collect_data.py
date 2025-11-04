import cv2
import mediapipe as mp
import numpy as np
import os
import csv

# --- 輔助函式：計算角度 ---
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

# 定義我們要儲存的特徵
# 順序很重要！
LEGS_FEATURES = ['l_knee', 'r_knee', 'l_hip', 'r_hip']
ARMS_FEATURES = ['l_elbow', 'r_elbow', 'l_shoulder', 'r_shoulder']

# --- 初始化 CSV 檔案 (如果不存在) ---
def initialize_csv(filename, headers):
    if not os.path.exists(filename):
        with open(filename, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers + ['label']) # 寫入標頭
            print(f"已建立 {filename}")

initialize_csv(LEGS_FILE, LEGS_FEATURES)
initialize_csv(ARMS_FILE, ARMS_FEATURES)

# --- 開啟相機 ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("錯誤: 無法開啟相機。")
    exit()

current_action_info = "準備中..."

print("--- 開始收集數據 ---")
print("按 '1': 儲存 [站立 + 手臂放下]")
print("按 '2': 儲存 [踏步 + 手臂放下]")
print("按 '3': 儲存 [站立 + 揮手]")
print("按 '4': 儲存 [踏步 + 揮手]")
print("按 'q': 退出")

while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("忽略空白影格。")
        continue

    image = cv2.flip(image, 1) # 鏡像翻轉
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)
    
    display_text = current_action_info

    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        try:
            landmarks = results.pose_landmarks.landmark
            
            # --- 計算所有需要的角度 ---
            # 腿部
            left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
            left_knee = landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value]
            left_ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]
            l_knee_angle = calculate_angle(left_hip, left_knee, left_ankle)
            
            right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
            right_knee = landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value]
            right_ankle = landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value]
            r_knee_angle = calculate_angle(right_hip, right_knee, right_ankle)
            
            l_hip_angle = calculate_angle(landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value], left_hip, left_knee)
            r_hip_angle = calculate_angle(landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value], right_hip, right_knee)
            
            # 手臂
            left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
            left_elbow = landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value]
            left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value]
            l_elbow_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)
            
            right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
            right_elbow = landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value]
            right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value]
            r_elbow_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)
            
            l_shoulder_angle = calculate_angle(left_hip, left_shoulder, left_elbow)
            r_shoulder_angle = calculate_angle(right_hip, right_shoulder, right_elbow)

            # --- 按鍵儲存邏輯 ---
            key = cv2.waitKey(5) & 0xFF
            
            leg_label = None
            arm_label = None
            
            if key == ord('1'):
                leg_label = "Standing"
                arm_label = "Arms_Down"
                current_action_info = "儲存: 站立 + 手臂放下"
            elif key == ord('2'):
                leg_label = "Marching"
                arm_label = "Arms_Down"
                current_action_info = "儲存: 踏步 + 手臂放下"
            elif key == ord('3'):
                leg_label = "Standing"
                arm_label = "Waving"
                current_action_info = "儲存: 站立 + 揮手"
            elif key == ord('4'):
                leg_label = "Marching"
                arm_label = "Waving"
                current_action_info = "儲存: 踏步 + 揮手"
            elif key == ord('q'):
                break

            # 如果按下了 1-4
            if leg_label and arm_label:
                # 準備特徵
                leg_features = [l_knee_angle, r_knee_angle, l_hip_angle, r_hip_angle]
                arm_features = [l_elbow_angle, r_elbow_angle, l_shoulder_angle, r_shoulder_angle]
                
                # 寫入腿部數據
                with open(LEGS_FILE, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(leg_features + [leg_label])
                
                # 寫入手臂數據
                with open(ARMS_FILE, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(arm_features + [arm_label])
                    
                print(f"已儲存: {leg_label} / {arm_label}")

        except Exception as e:
            # print(f"偵測錯誤: {e}")
            pass # 忽略單幀錯誤

    # 顯示提示文字
    cv2.putText(image, "按鍵 1:站立+放下 2:踏步+放下 3:站立+揮手 4:踏步+揮手", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(image, f"狀態: {display_text}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imshow("1. Collect Data (Press 'q' to quit)", image )

cap.release()
cv2.destroyAllWindows()
