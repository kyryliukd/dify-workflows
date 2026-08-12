import os
import math
import argparse
import numpy as np
import librosa
import soundfile as sf
import onnxruntime as ort

# =====================================================================
# КОНСТАНТИ ТА ПАРАМЕТРИ
# =====================================================================
SAMPLE_RATE = 16000
N_SAMPLES = 16640   
DIFFUSION_STEPS = 20  # Можна збільшити до 50 для вищої якості

WIN_LENGTH = 512
HOP_LENGTH = 256
N_FFT = 512

time_frames = 64
n_freqs = 256    

# Diffusion schedule constants
min_signal_rate = 0.02
max_signal_rate = 0.95

# =====================================================================
# МАТЕМАТИКА ЦИКЛУ ДИФУЗІЇ (NUMPY)
# =====================================================================
def diffusion_schedule(diffusion_times):
    """Розрахунок коефіцієнтів шуму та сигналу (як у схемі Keras)"""
    start_angle = np.arccos(max_signal_rate)
    end_angle = np.arccos(min_signal_rate)
    diffusion_angles = start_angle + diffusion_times * (end_angle - start_angle)
    return np.sin(diffusion_angles), np.cos(diffusion_angles)

def run_reverse_diffusion(onnx_session, condition_spec):
    """
    Чистий NumPy-цикл денойзингу. 
    Приймає спектрограму умови (1, 64, 256, 1) та повертає очищену спектрограму.
    """
    num_images = condition_spec.shape[0]
    step_size = 1.0 / DIFFUSION_STEPS
    
    # Створюємо початковий чистий випадковий шум (стандартний Гаусів розподіл)
    next_noisy_images = np.random.normal(size=(num_images, time_frames, n_freqs, 1)).astype(np.float32)
    
    # Отримуємо імена входів та виходів ONNX моделі
    input_names = [inp.name for inp in onnx_session.get_inputs()]
    output_name = onnx_session.get_outputs()[0].name
    
    for step in range(DIFFUSION_STEPS):
        noisy_images = next_noisy_images
        
        # Визначаємо поточний час дифузії (від 1.0 до 0.0)
        diffusion_times = np.ones((num_images, 1, 1, 1), dtype=np.float32) - step * step_size
        noise_rates, signal_rates = diffusion_schedule(diffusion_times)
        
        # Конкатенуємо поточний зашумлений таргет та нашу умову в один тензор [B, 64, 256, 2]
        network_input = np.concatenate([noisy_images, condition_spec], axis=-1).astype(np.float32)
        
        # Розраховуємо дисперсію шуму для входу моделі
        noise_variances = (noise_rates ** 2).astype(np.float32)
        
        # Переводимо вхідні тензори у float16 для роботи з квантованою моделлю
        network_input_fp16 = network_input.astype(np.float16)
        noise_variances_fp16 = noise_variances.astype(np.float16)
        
        # Запускаємо передбачення шуму через ONNX Runtime
        pred_noises_fp16 = onnx_session.run([output_name], {
            input_names[0]: network_input_fp16,
            input_names[1]: noise_variances_fp16
        })[0]
        
        # Повертаємо результат назад у float32 для стабільності математики кроків
        pred_noises = pred_noises_fp16.astype(np.float32)
        
        # Формула відновлення зображення (Denoise step)
        pred_images = (noisy_images - noise_rates * pred_noises) / signal_rates
        
        # Розрахунок стану для наступного кроку
        next_diffusion_times = diffusion_times - step_size
        
        # Запобігаємо виходу часу за межі 0.0
        next_diffusion_times = np.maximum(next_diffusion_times, 0.0)
        
        next_noise_rates, next_signal_rates = diffusion_schedule(next_diffusion_times)
        next_noisy_images = next_signal_rates * pred_images + next_noise_rates * pred_noises
        
    return pred_images

# =====================================================================
# ЦИФРОВА ОБРОБКА СИГНАЛІВ (STFT / GRIFFIN-LIM)
# =====================================================================
def audio_to_log_mag(audio):
    """Аналог tf.signal.stft на чистому numpy за допомогою librosa.stft"""
    stft_matrix = librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH, center=False)
    spectrogram = np.abs(stft_matrix)
    
    # Обрізаємо до потрібних розмірів (256, 64)
    spectrogram = spectrogram[:n_freqs, :time_frames]
    
    # Логарифмування log1p (як tf.math.log1p)
    log_mag = np.log1p(spectrogram)
    
    # Транспонуємо у форму (time_frames, n_freqs) -> (64, 256)
    return np.transpose(log_mag)

def log_spectrogram_to_audio(spectrogram):
    """Алгоритм Гріффіна-Лі з безпечним відновленням амплітуди"""
    spec = np.squeeze(spectrogram)
    if len(spec.shape) == 3:
        spec = spec[..., 0]
        
    if spec.shape[0] == time_frames:
        spec = np.transpose(spec)  # Переводимо назад у частотну орієнтацію (256, 64)
        
    # Захист від занадто високих значень перед експонентою (обрізаємо аномальні викиди)
    spec = np.clip(spec, 0.0, 10.0)
    
    # Повертаємо амплітуду з логарифмічного простору
    magnitude = np.expm1(spec)
    magnitude = np.maximum(magnitude, 0.0)
    
    # Відновлюємо 257-му частоту нулями для повноцінного матричного розміру librosa
    padded_magnitude = np.pad(magnitude, ((0, 1), (0, 0)), mode='constant')
    
    # Оптимізований Гріффін-Лі
    audio = librosa.griffinlim(
        padded_magnitude,
        n_iter=64, # 64 ітерацій цілком достатньо для швидкого та якісного відновлення
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        momentum=0.99,
        init='random',
        length=N_SAMPLES,
        center=False
    )
    return audio

# =====================================================================
# ОСНОВНИЙ ПАЙПЛАЙН ОБРОБКИ АУДІО
# =====================================================================
def process_long_audio(onnx_session, input_path, output_path):
    y, _ = librosa.load(input_path, sr=SAMPLE_RATE, mono=True)
    total_samples = len(y)
    
    chunk_len = 16384  
    hop_len = 8192     
    
    output_audio = np.zeros(total_samples + chunk_len)
    window_weights = np.zeros(total_samples + chunk_len)
    window = np.hanning(chunk_len)
    
    steps = range(0, total_samples, hop_len)
    print(f"Починаємо обробку через ONNX Runtime FP16. Сегментів: {len(steps)}")
    
    # Стандартні константи нормалізації для log-mag спектрограм мовлення
    GLOBAL_MEAN = 0.235
    GLOBAL_VARIANCE = 0.141
    GLOBAL_STD = math.sqrt(GLOBAL_VARIANCE)

    for start in steps:
        end = start + chunk_len
        chunk = y[start:end]
        
        if len(chunk) < chunk_len:
            pad_len = chunk_len - len(chunk)
            chunk = np.pad(chunk, (0, pad_len))
        
        padded_chunk = np.pad(chunk, (0, N_SAMPLES - chunk_len))
        
        # 1. Розраховуємо спектрограму умови
        spec = audio_to_log_mag(padded_chunk)
        
        # 2. Формуємо вхідний масив форми [1, 64, 256, 1]
        model_input_cond = np.expand_dims(np.expand_dims(spec, axis=0), axis=-1)
        
        # КРИТИЧНО: Стандартизація під масштаб тренування (Z-score)
        normalized_cond = (model_input_cond - GLOBAL_MEAN) / GLOBAL_STD
        
        # 3. Запускаємо дифузію
        gen_spec_norm = run_reverse_diffusion(onnx_session, normalized_cond)
        
        # 4. ДЕНОРМАЛІЗАЦІЯ (Повертаємо у вихідний логарифмічний масштаб)
        gen_spec_denorm = GLOBAL_MEAN + gen_spec_norm * GLOBAL_STD
        
        # Обрізаємо аномальні викиди як у train.py (0.0 - 12.0)
        gen_spec = np.clip(gen_spec_denorm, 0.0, 12.0)
        
        # 5. Перетворюємо спектрограму назад у звук
        pred_audio = log_spectrogram_to_audio(gen_spec[0])
        
        # Динамічна стабілізація гучності сегмента (Запобігає ривкам та затуханню)
        max_amp = np.max(np.abs(pred_audio))
        if max_amp > 1e-4:
            pred_audio = pred_audio / max_amp  # Вирівнюємо кожен шматок до 1.0 перед вікном Ханнінга
            
        pred_audio = pred_audio[:chunk_len]
        
        # Накладання вікна (Overlap-Add)
        output_audio[start:end] += pred_audio * window
        window_weights[start:end] += window
        
    # Згладжуємо перекриття вікон
    with np.errstate(divide='ignore', invalid='ignore'):
        final_audio = np.where(window_weights > 1e-4, output_audio / window_weights, 0.0)
        
    final_audio = final_audio[:total_samples]
    
    # Фінальна нормалізація всього файлу під цифровий стандарт гучності
    final_max = np.max(np.abs(final_audio))
    if final_max > 0:
        final_audio = (final_audio / final_max) * 0.95
    
    sf.write(output_path, final_audio, SAMPLE_RATE)
    print(f"\n[УСПІХ] Результат збережено: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inference script for Audio Super Resolution (ONNX FP16)")
    parser.add_argument("--input", type=str, required=True, help="Шлях до вхідного аудіо (.wav)")
    parser.add_argument("--output", type=str, default="enhanced_output.wav", help="Шлях для збереження")
    parser.add_argument("--model", type=str, default="checkpoints/diffusion_model_fp16.onnx", help="Шлях до ONNX моделі")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Помилка: Вхідний файл {args.input} не знайдено.")
        exit(1)
        
    if not os.path.exists(args.model):
        print(f"Помилка: ONNX модель не знайдено за шляхом {args.model}.")
        exit(1)
        
    print(f"Ініціалізація ONNX Runtime сесії для {args.model}...")
    session = ort.InferenceSession(args.model)
    
    process_long_audio(session, args.input, args.output)