import cv2
import mediapipe as mp
import numpy as np
import joblib

# --- 輔助函式：計算角度 (與 1_1_... 相同) ---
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

# --- 載入模型 ---
try:
    legs_model = joblib.load('legs_model.pkl')
    arms_model = joblib.load('arms_model.pkl')
    print("模型載入成功！")
except FileNotFoundError:
    print("錯誤: 找不到 'legs_model.pkl' 或 'arms_model.pkl'。")
    print("請先執行 2_train_models.py 來訓練模型。")
    exit()

# 開啟相機
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("錯誤: 無法開啟相機。")
    exit()

while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("忽略空白影格。")
        continue

    image = cv2.flip(image, 1) # 鏡像翻轉，符合直覺
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)
    
    # 預設狀態
    leg_action = "N/A"
    arm_action = "N/A"
    final_status = "偵測中..."
    color = (128, 128, 128) # <--- ### 錯誤修正：在這裡加入預設顏色 ###
    
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        try:
            landmarks = results.pose_landmarks.landmark
            
            # --- 計算所有需要的角度 (必須與訓練時*完全一致*) ---
            left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
            left_knee = landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value]
            left_ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]
            l_knee_angle = calculate_angle(left_hip, left_knee, left_ankle)
            l_ankle_angle = calculate_angle(left_knee, left_ankle, landmarks[mp_pose.PoseLandmark.LEFT_FOOT_INDEX.value])

            right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
            right_knee = landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value]
            right_ankle = landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value]
            r_knee_angle = calculate_angle(right_hip, right_knee, right_ankle)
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

            # --- 準備特徵 ---
            leg_features = [l_knee_angle, r_knee_angle, l_hip_angle, r_hip_angle, l_ankle_angle, r_ankle_angle]
            arm_features = [l_elbow_angle, r_elbow_angle, l_shoulder_angle, r_shoulder_angle]
            
            # --- 進行預測 ---
            leg_action = legs_model.predict([leg_features])[0]
            arm_action = arms_model.predict([arm_features])[0]
            
            # --- (重要！) 組合邏輯：將兩個模型的預測轉換為單一狀態 ---
            if leg_action == "Standing" and arm_action == "Arms_Down":
                final_status = "無動作"
                color = (0, 255, 0) # 綠色
            elif leg_action == "Marching" and arm_action == "Arms_Down":
                final_status = "原地踏步"
                color = (255, 0, 0) # 藍色
            elif leg_action == "Standing" and arm_action == "Waving":
                final_status = "揮手"
                color = (0, 255, 255) # 黃色
            elif leg_action == "Marching" and arm_action == "Waving":
                final_status = "踏步 + 揮手"
                color = (0, 0, 255) # 紅色
            elif leg_action == "Squatting":
                # 這會捕捉所有深蹲動作 (無論手臂在幹嘛)
                final_status = f"深蹲 ({arm_action})"
                color = (255, 0, 255) # 洋紅色
            else:
                # 捕捉其他未定義的組合
                final_status = f"{leg_action} / {arm_action}"
                color = (255, 255, 255) # 白色
            
        except Exception as e:
            # print(f"預測時發生錯誤: {e}")
            final_status = "偵測關節點..."
            color = (128, 128, 128) # 灰色
            
    # --- 在畫面上顯示最終狀態 ---
    cv2.putText(image, final_status, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    
    # 顯示原始預測 (用於偵錯)
    # cv2.putText(image, f"Legs: {leg_action} | Arms: {arm_action}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # (修正了中文標題的潛在問題)
    cv2.imshow('3_0. Live KNN Inference (Press q to quit)', image)

    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
