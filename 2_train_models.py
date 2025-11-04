import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import joblib

# --- 設定 ---
LEGS_FILE = 'legs_data.csv'
ARMS_FILE = 'arms_data.csv'

LEGS_MODEL_FILE = 'legs_model.pkl'
ARMS_MODEL_FILE = 'arms_model.pkl'

# --- 訓練 "腿部" 模型 ---
print(f"--- 開始訓練 腿部模型 ({LEGS_FILE}) ---")
try:
    # 讀取腿部數據
    df_legs = pd.read_csv(LEGS_FILE)
    
    # X = 特徵 (所有 'label' 欄位以外的欄位)
    # y = 標籤 ('label' 欄位)
    # (*** 這就是自動化的地方 ***)
    X_legs = df_legs.drop('label', axis=1)
    y_legs = df_legs['label']
    
    # 檢查是否有足夠的數據
    if y_legs.empty:
        print(f"錯誤: {LEGS_FILE} 中沒有數據可供訓練。")
    elif len(y_legs.unique()) < 2:
        print(f"錯誤: 至少需要兩種不同的腿部標籤才能訓練模型。")
        print(f"目前偵測到的標籤: {y_legs.unique()}")
    else:
        # 分割訓練集和測試集
        X_train_l, X_test_l, y_train_l, y_test_l = train_test_split(X_legs, y_legs, test_size=0.2, random_state=42, stratify=y_legs)
        
        # 初始化 KNN 模型
        knn_legs = KNeighborsClassifier(n_neighbors=5)
        
        # 訓練模型
        knn_legs.fit(X_train_l, y_train_l)
        
        # 評估模型
        y_pred_l = knn_legs.predict(X_test_l)
        accuracy_l = accuracy_score(y_test_l, y_pred_l)
        
        print(f"腿部模型訓練完成。")
        print(f"偵測到的腿部標籤: {y_legs.unique()}")
        print(f"使用的特徵欄位: {list(X_legs.columns)}")
        print(f"測試準確率 (Accuracy): {accuracy_l * 100:.2f}%")
        
        # 儲存模型
        joblib.dump(knn_legs, LEGS_MODEL_FILE)
        print(f"模型已儲存至 {LEGS_MODEL_FILE}")

except FileNotFoundError:
    print(f"錯誤: 找不到 {LEGS_FILE}。請先執行 1_1_collect_data_video.py。")
except Exception as e:
    print(f"訓練腿部模型時發生錯誤: {e}")


# --- 訓練 "手臂" 模型 ---
print(f"\n--- 開始訓練 手臂模型 ({ARMS_FILE}) ---")
try:
    # 讀取手臂數據
    df_arms = pd.read_csv(ARMS_FILE)
    
    # X = 特徵, y = 標籤
    # (*** 這就是自動化的地方 ***)
    X_arms = df_arms.drop('label', axis=1)
    y_arms = df_arms['label']

    if y_arms.empty:
        print(f"錯誤: {ARMS_FILE} 中沒有數據可供訓練。")
    elif len(y_arms.unique()) < 2:
        print(f"錯誤: 至少需要兩種不同的手臂標籤才能訓練模型。")
        print(f"目前偵測到的標籤: {y_arms.unique()}")
    else:
        # 分割訓練集和測試集
        X_train_a, X_test_a, y_train_a, y_test_a = train_test_split(X_arms, y_arms, test_size=0.2, random_state=42, stratify=y_arms)
        
        # 初始化 KNN 模型
        knn_arms = KNeighborsClassifier(n_neighbors=5)
        
        # 訓練模型
        knn_arms.fit(X_train_a, y_train_a)
        
        # 評估模型
        y_pred_a = knn_arms.predict(X_test_a)
        accuracy_a = accuracy_score(y_test_a, y_pred_a)
        
        print(f"手臂模型訓練完成。")
        print(f"偵測到的手臂標籤: {y_arms.unique()}")
        print(f"使用的特徵欄位: {list(X_arms.columns)}")
        print(f"測試準確率 (Accuracy): {accuracy_a * 100:.2f}%")
        
        # 儲存模型
        joblib.dump(knn_arms, ARMS_MODEL_FILE)
        print(f"模型已儲存至 {ARMS_MODEL_FILE}")

except FileNotFoundError:
    print(f"錯誤: 找不到 {ARMS_FILE}。請先執行 1_1_collect_data_video.py。")
except Exception as e:
    print(f"訓練手臂模型時發生錯誤: {e}")

print("\n--- 訓練結束 ---")

