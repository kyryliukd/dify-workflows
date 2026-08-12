import subprocess
from pathlib import Path

import numpy as np
import pyworld as pw
import soundfile as sf
import onnxruntime as ort  
import pickle
import time

# =========================
# CONFIG
# =========================

ROOT = Path(__file__).parent.parent

WORK = ROOT / "work"
MODELS = WORK / "models"

TMP = Path(__file__).parent / "tmp"
TMP.mkdir(exist_ok=True)

SR = 16000
FRAME_PERIOD = 0.005

# =========================
# LOAD MODELS (ONNX Runtime)
# =========================

print("Завантаження ONNX моделей...")
# Використовуємо оригінальні float32 моделі
duration_session = ort.InferenceSession(str(MODELS / "duration.onnx"))
acoustic_session = ort.InferenceSession(str(MODELS / "acoustic.onnx"))

with open(MODELS / "encoder.pkl", "rb") as f:
    phone_encoder = pickle.load(f)

# Отримуємо імена вхідних та вихідних тензорів
duration_input_name = duration_session.get_inputs()[0].name
duration_output_name = duration_session.get_outputs()[0].name
acoustic_output_name = acoustic_session.get_outputs()[0].name

# =========================
# G2P (MFA)
# =========================

def text_to_phonemes(text):
    input_txt = TMP / "input.txt"
    output_txt = TMP / "output.txt"

    input_txt.write_text(text, encoding="utf-8")

    cmd = f"""
    source ~/miniforge3/etc/profile.d/conda.sh && \
    conda activate mfa && \
    mfa g2p \
    "{input_txt}" \
    ukrainian_mfa \
    "{output_txt}"
    """

    subprocess.run(cmd, shell=True, executable="/bin/bash", check=True)

    phones_set = set()
    phones = ["pau"]

    with open(output_txt, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue

            tuple_word = tuple(parts[0])
            if tuple_word not in phones_set:
                phones_set.add(tuple_word)
                phones.extend(parts[1:])
                phones.append("pau")

    return phones

# =========================
# CONTEXT BUILD
# =========================

def build_context(phones):
    contexts = []
    for i in range(len(phones)):
        prev_phone = phones[i - 1] if i > 0 else "<bos>"
        cur_phone = phones[i]
        next_phone = phones[i + 1] if i < len(phones) - 1 else "<eos>"
        contexts.append([prev_phone, cur_phone, next_phone])
    return contexts

# =========================
# ENCODE CONTEXT
# =========================

def encode_context(contexts):
    X = []
    for ctx in contexts:
        try:
            X.append(phone_encoder.transform(ctx))
        except ValueError:
            X.append(phone_encoder.transform([
                "<bos>" if x not in phone_encoder.classes_ else x
                for x in ctx
            ]))
    return np.array(X, dtype=np.int32)

# =========================
# DURATION PREDICTION (ONNX)
# =========================

def predict_durations(X):
    # Модель тривалості очікує float32 на вході
    X_onnx = np.array(X, dtype=np.float32)
    
    if len(X_onnx.shape) == 1:
        X_onnx = np.expand_dims(X_onnx, axis=0)
        
    input_name = duration_session.get_inputs()[0].name
    outputs = duration_session.run(None, {input_name: X_onnx})
    
    # Випрямляємо масив у одновимірний вектор чистих float-значень
    return np.array(outputs[0], dtype=np.float32).flatten()

# =========================
# MAKE LABELS
# =========================

def make_labels(phones, durations):
    labels = []
    current = 0
    for phone, dur in zip(phones, durations):
        start = current
        end = current + int(dur * 1e7)
        labels.append((start, end, phone))
        current = end
    return labels

# =========================
# ACOUSTIC PREDICTION (ONNX)
# =========================

def predict_acoustic(X, durations):
    phones = []
    positions = []

    f0_frames = []
    spec_frames = []

    # Приводимо X до float32, оскільки acoustic.onnx теж побудований на Keras-моделі
    X_acoustic = np.array(X, dtype=np.float32)

    for i in range(len(X_acoustic)):
        # Безпечно округлюємо тривалість за допомогою NumPy
        raw_dur = float(durations[i])
        frame_count = max(
            1,
            int(np.round(raw_dur / FRAME_PERIOD))
        )

        for frame_idx in range(frame_count):
            if frame_count <= 1:
                rel_pos = 0.0
            else:
                rel_pos = frame_idx / (frame_count - 1)

            phones.append(X_acoustic[i])
            positions.append([rel_pos])

    # Формуємо фінальні масиви для ONNX
    # КРИТИЧНО: оригінальна модель очікує float32 для обох входів!
    phones_onnx = np.asarray(phones, dtype=np.float32)
    positions_onnx = np.asarray(positions, dtype=np.float32)

    print("phones для ONNX:", phones_onnx.shape, phones_onnx.dtype)
    print("positions для ONNX:", positions_onnx.shape, positions_onnx.dtype)

    # Автоматично дізнаємося точні назви вхідних портів, які присвоїв ONNX
    acoustic_input_names = [inp.name for inp in acoustic_session.get_inputs()]
    print(f"ONNX очікує входи з іменами: {acoustic_input_names}")

    # Запуск акустичної моделі з динамічними іменами портів та правильними типами
    preds = acoustic_session.run(
        [acoustic_output_name],
        {
            acoustic_input_names[0]: phones_onnx,
            acoustic_input_names[1]: positions_onnx
        }
    )[0]  # Отримуємо перший вихідний масив

    pau_id = phone_encoder.transform(["pau"])[0]

    for i, pred in enumerate(preds):
        pred = np.asarray(pred, dtype=np.float64)
        pred_f0 = float(pred[0])

        if pred_f0 < 30.0:
            f0_value = 0.0
        else:
            f0_value = pred_f0

        spec_value = pred[1:]

        if len(spec_value) != 513:
            raise RuntimeError(f"Expected 513 bins, got {len(spec_value)}")
        
        # Перевірка на паузу за індексом [1] (cur_phone)
        if int(phones[i][1]) == int(pau_id):
            f0_value = 0.0
            spec_value.fill(1e-6)

        f0_frames.append(f0_value)
        spec_frames.append(spec_value)

    return (
        np.asarray(f0_frames, dtype=np.float64),
        np.asarray(spec_frames, dtype=np.float64)
    )

# =========================
# SYNTHESIS (WORLD)
# =========================

def synthesize(f0, spectrogram):
    if len(f0) == 0:
        raise RuntimeError("Empty f0")

    spectrogram = np.nan_to_num(spectrogram)
    f0 = np.nan_to_num(f0)
    spectrogram = np.maximum(spectrogram, 1e-6)
    ap = np.ones_like(spectrogram) * 0.001

    wav = pw.synthesize(
        f0,
        spectrogram,
        ap,
        SR,
        FRAME_PERIOD * 1000.0
    )
    return wav

# =========================
# MAIN
# =========================

def main():
    text = input("TEXT > ").strip()
    if not text:
        return
    
    text = text.lower()

    print("\nG2P...")
    phones = text_to_phonemes(text)
    print("\nPHONES:", phones)

    print("\nBuilding context...")
    contexts = build_context(phones)

    print("\nEncoding...")
    X = encode_context(contexts)

    print("\nPredicting durations...")
    durations = predict_durations(X)

    labels = make_labels(phones, durations)

    print("\nLABELS:")
    for l in labels:
        print(l)

    start = time.time()

    print("\nPredicting acoustic...")
    f0, spec = predict_acoustic(X, durations)

    print("\nSynthesizing...")
    wav = synthesize(f0, spec)

    end = time.time()
    print(f"\nExecution took {end - start:.4f} seconds")

    (ROOT / "audio").mkdir(exist_ok=True)
    out_path = ROOT / "audio" / f"{text}.wav"
    sf.write(out_path, wav, SR)

    print("\nDONE:", out_path)

if __name__ == "__main__":
    main()