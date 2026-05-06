import sounddevice as sd
from scipy.io.wavfile import write
import os

fs = 44100
seconds = 5

save_path = r"data/noise"

os.makedirs(save_path, exist_ok=True)

for i in range(1, 51):   # 1~10개 저장
    print(f"{i}번 녹음 준비...")
    sd.sleep(1000)

    print("녹음 중...")
    audio = sd.rec(int(seconds * fs), samplerate=fs, channels=1)
    sd.wait()

    filename = os.path.join(save_path, f"nonoise{i}.wav")
    write(filename, fs, audio)

    print(f"저장 완료: nonoise{i}.wav")