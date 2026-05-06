import os
import numpy as np
import librosa
import sounddevice as sd
import joblib
import time
from collections import deque

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "siren_model.pkl")

model = joblib.load(MODEL_PATH)

COOLDOWN = 10
last_detect_time = 0

fs = 22050
seconds = 1

THRESHOLD = 0.95        # 사이렌 확률 기준
WINDOW_SIZE = 2         # 최근 3번 결과 저장
REQUIRED_COUNT = 1      # 3번 중 2번 이상이면 감지

recent_results = deque(maxlen=WINDOW_SIZE)

def extract_feature(audio):
    mfcc = librosa.feature.mfcc(y=audio, sr=fs, n_mfcc=13)
    feature = np.mean(mfcc.T, axis=0)
    return feature.reshape(1, -1)

print("실시간 사이렌 감지 시작...")

while True:
    print("\n듣는 중...")

    audio = sd.rec(int(seconds * fs), samplerate=fs, channels=1)
    sd.wait()

    audio = audio.flatten()

    feature = extract_feature(audio)

    prob = model.predict_proba(feature)[0]

    noise_prob = prob[0]
    siren_prob = prob[1]

    is_siren = siren_prob >= THRESHOLD
    recent_results.append(is_siren)

    siren_count = sum(recent_results)

    current_time = time.time()

    print("Noise:", round(noise_prob * 100, 1), "%")
    print("Siren:", round(siren_prob * 100, 1), "%")
    print("최근 판정:", list(recent_results))

    if (
            len(recent_results) == WINDOW_SIZE
            and siren_count >= REQUIRED_COUNT
            and current_time - last_detect_time > COOLDOWN
    ):
        print("🚨 최종 사이렌 감지!")
        last_detect_time = current_time
        recent_results.clear()
    elif    current_time - last_detect_time <= COOLDOWN:
        print("쿨타임 중... 카메라/YOLO 처리 구간")

    else:
        print("일반 소음 또는 대기")