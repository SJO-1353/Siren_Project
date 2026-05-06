import os
import numpy as np
import librosa
import joblib

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# 폴더 경로
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

SIREN_PATH = os.path.join(BASE_DIR, "data", "siren")
NOISE_PATH = os.path.join(BASE_DIR, "data", "noise")

X = []
y = []

# MFCC 추출 함수
def extract_feature(file_path):
    audio, sr = librosa.load(file_path, sr=22050)

    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)

    feature = np.mean(mfcc.T, axis=0)

    return feature

# 사이렌 데이터 읽기
for file in os.listdir(SIREN_PATH):
    path = os.path.join(SIREN_PATH, file)

    try:
        feature = extract_feature(path)
        X.append(feature)
        y.append(1)   # 사이렌
    except:
        print("읽기 실패:", file)

# 노이즈 데이터 읽기
for file in os.listdir(NOISE_PATH):
    path = os.path.join(NOISE_PATH, file)

    try:
        feature = extract_feature(path)
        X.append(feature)
        y.append(0)   # 노이즈
    except:
        print("읽기 실패:", file)

X = np.array(X)
y = np.array(y)

print("총 데이터 수:", len(X))

# 학습용 / 테스트용 분리
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# SVM 모델 생성
model = SVC(
    kernel='rbf',
    C=10,
    gamma='scale',
    class_weight='balanced',
    probability=True
)

# 학습
model.fit(X_train, y_train)

# 예측
pred = model.predict(X_test)

# 정확도 출력
acc = accuracy_score(y_test, pred)
print("정확도:", round(acc * 100, 2), "%")

print(classification_report(y_test, pred))

# 모델 저장
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "siren_model.pkl")

joblib.dump(model, MODEL_PATH)

print("모델 저장 완료:", MODEL_PATH)