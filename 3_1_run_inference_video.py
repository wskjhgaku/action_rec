import cv2
import mediapipe as mp
import numpy as np
import joblib
# (移除了 platform 和 PIL 的 import)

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

# --- (移除了 get_chinese_font 和 put_text_chinese 函式) ---


# --- 設定 ---
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# --- ### (重要！) 修改這裡的影片路徑 ### ---
INPUT_VIDEO_FILE = "marching_arms_down.mov" # <--- 指定您要 *讀取* 的影片
OUTPUT_VIDEO_FILE = "marching.mp4" # <--- 指定您要 *儲存* 的影片名稱
# --- ### 修改結束 ### ---

# --- ### 新增：顯示與緩衝設定 ### ---
DISPLAY_WIDTH = 720  # 預覽視窗的寬度 (像素)
STATUS_BUFFER_FRAMES = 10 # 連續 10 幀偵測到新動作才切換狀態
# --- ### 新增結束 ### ---


# --- 載入模型 ---
try:
    legs_model = joblib.load('legs_model.pkl')
    arms_model = joblib.load('arms_model.pkl')
    print("模型載入成功！")
except FileNotFoundError:
    print("錯誤: 找不到 'legs_model.pkl' 或 'arms_model.pkl'。")
    print("請先執行 2_train_models.py 來訓練模型。")
    exit()

# --- (移除了載入中文字型的區塊) ---

# 開啟影片檔案
cap = cv2.VideoCapture(INPUT_VIDEO_FILE)
if not cap.isOpened():
    print(f"錯誤: 無法開啟影片檔案 {INPUT_VIDEO_FILE}")
    exit()

# --- 設定影片儲存 (VideoWriter) ---
# 取得原始影片的寬高和 FPS
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

# 設定影片編碼器
fourcc = cv2.VideoWriter_fourcc(*'mp4v') # 'mp4v' 是 .mp4 的編碼器
# 初始化 VideoWriter (使用原始寬高)
writer = cv2.VideoWriter(OUTPUT_VIDEO_FILE, fourcc, fps, (frame_width, frame_height))

# --- ### 新增：計算顯示高度 ### ---
# 根據 DISPLAY_WIDTH 計算顯示高度以保持寬高比
display_height = int(DISPLAY_WIDTH / frame_width * frame_height)
# --- ### 新增結束 ### ---

# --- ### 新增：緩衝狀態變數 ### ---
current_final_status = "Detecting..." # 當前顯示的狀態
current_color = (128, 128, 128)      # 當前顯示的顏色
status_counter = 0                   # 新狀態的計數器
predicted_status = "Detecting..."    # 這一幀預測的狀態
predicted_color = (128, 128, 128)    # 這一幀預測的顏色
# --- ### 新增結束 ### ---


print(f"開始處理影片: {INPUT_VIDEO_FILE}...")

while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("影片處理完畢。")
        break

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)
    
    # 預設狀態 (已改為英文)
    leg_action = "N/A"
    arm_action = "N/A"
    
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        try:
            landmarks = results.pose_landmarks.landmark
            
            # --- 計算所有需要的角度 (與訓練時*完全一致*) ---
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
            
            # --- (重要！) 組合邏輯：(儲存到 'predicted_status' 而非 'final_status') ---
            if leg_action == "Standing" and arm_action == "Arms_Down":
                predicted_status = "Idle"
                predicted_color = (0, 255, 0) # 綠色
            elif leg_action == "Marching" and arm_action == "Arms_Down":
                predicted_status = "Marching"
                predicted_color = (255, 0, 0) # 藍色
            elif leg_action == "Standing" and arm_action == "Waving":
                predicted_status = "Waving"
                predicted_color = (0, 255, 255) # 黃色
            elif leg_action == "Marching" and arm_action == "Waving":
                predicted_status = "Marching + Waving"
                predicted_color = (0, 0, 255) # 紅色
            elif leg_action == "Squatting":
                predicted_status = f"Squatting ({arm_action})"
                predicted_color = (255, 0, 255) # 洋紅色
            else:
                predicted_status = f"{leg_action} / {arm_action}"
                predicted_color = (255, 255, 255) # 白色
            
        except Exception as e:
            # print(f"預測時發生錯誤: {e}")
            predicted_status = "Detecting joints..."
            predicted_color = (128, 128, 128) # 灰色
            
    else:
        predicted_status = "No person detected"
        predicted_color = (128, 128, 128) # 灰色

    # --- ### 新增：狀態緩衝邏輯 ### ---
    if predicted_status == current_final_status:
        status_counter = 0 # 如果狀態相同，重置計數器
    else:
        status_counter += 1 # 如果狀態不同，開始計數
        
    # 只有當新狀態連續出現 N 幀時，才更新 "當前顯示的狀態"
    if status_counter >= STATUS_BUFFER_FRAMES:
        current_final_status = predicted_status
        current_color = predicted_color
        status_counter = 0
    # --- ### 新增結束 ### ---
            
    # --- 在影像上繪製 "當前" (緩衝後的) 狀態 ---
    cv2.putText(image, current_final_status, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, current_color, 3)
    
    # 顯示原始預測 (用於偵錯, 可選)
    # cv2.putText(image, f"Debug: {leg_action} | {arm_action}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # --- 儲存這個影格 (儲存原始尺寸的 'image') ---
    writer.write(image)
    
    # --- ### 新增：建立並顯示 "縮小後" 的影像 ### ---
    display_image = cv2.resize(image, (DISPLAY_WIDTH, display_height))
    cv2.imshow('3_1. Processing Video (Press q to stop early)', display_image) 
    # --- ### 新增結束 ### ---

    if cv2.waitKey(1) & 0xFF == ord('q'): 
        print("處理被手動中斷。")
        break

print(f"處理完成！影片已儲存至: {OUTPUT_VIDEO_FILE}")
cap.release()
writer.release()
cv2.destroyAllWindows()

