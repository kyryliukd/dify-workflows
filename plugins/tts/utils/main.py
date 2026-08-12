import os
import time
from pathlib import Path
import soundfile as sf
import onnxruntime as ort  # Додали для ініціалізації сесії дифузії

# Імпортуємо логіку з твоїх скриптів
from utils import synth
from utils import inference

def main(phones: list):
    # Шляхи до папок та файлів
    root_dir = Path(__file__).parent.parent
    audio_dir = root_dir / "audio"
    audio_dir.mkdir(exist_ok=True)
    
    # Новий шлях до нашої квантованої ONNX моделі дифузії
    onnx_model_path = "checkpoints/diffusion_model_fp16.onnx" 
    
    # Створюємо назви для файлів на основі тексту
    before_path = audio_dir / "audio_low.wav"
    after_path = audio_dir / "audio_enhanced.wav"

    try:
        print("\n=== ЕТАП 1: Синтез мовлення (WORLD ONNX) ===")
        print("-> Побудова контексту та кодування...")
        contexts = synth.build_context(phones)
        X = synth.encode_context(contexts)

        print("-> Прогнозування тривалості фонем...")
        durations = synth.predict_durations(X)

        print("-> Акустична модель (генерація параметрів)...")
        f0, spec = synth.predict_acoustic(X, durations)

        print("-> WORLD Вокодер: Синтез аудіосигналу...")
        wav_before = synth.synthesize(f0, spec)
        
        # Зберігаємо базове TTS аудіо
        sf.write(before_path, wav_before, synth.SR)
        print(f"Базове аудіо збережено: {before_path}")

        print("\n=== ЕТАП 2: Покращення якості (Diffusion SR ONNX FP16) ===")
        start_time = time.time()
        
        # Перевіряємо наявність ONNX моделі
        if not os.path.exists(onnx_model_path):
            raise FileNotFoundError(f"ONNX модель дифузії не знайдено за шляхом: {onnx_model_path}")
            
        print(f"-> Ініціалізація ONNX Runtime сесії для дифузії...")
        # Створюємо сесію один раз тут і передаємо її в процесор звуку
        diffusion_session = ort.InferenceSession(onnx_model_path)
        
        print("-> Запуск дифузійного процесу покращення...")
        # Передаємо diffusion_session замість старої моделі Keras
        inference.process_long_audio(diffusion_session, str(before_path), str(after_path))
        
        end_time = time.time()
        print(f"\nПокращення завершено успішно за {end_time - start_time:.2f} сек.!")
        print(f"Фінальний файл збережено: {after_path}")

    except Exception as e: 
        print(f"\nСталася помилка під час виконання: {e}")

if __name__ == "__main__":
    main()