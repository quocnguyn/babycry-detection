import os
import glob
import random
import librosa
import numpy as np

# ==============================================================================
# CẤU HÌNH & THAM SỐ
# ==============================================================================
SAMPLE_RATE = 16000
N_MFCC = 16 
FRAME_LENGTH_MS = 50 
HOP_LENGTH_PERCENT = 0.5 

N_FFT = int(SAMPLE_RATE * FRAME_LENGTH_MS / 1000)
HOP_LENGTH = int(N_FFT * HOP_LENGTH_PERCENT)
INPUT_SHAPE = (16, 41, 1)

# --- Cố gắng import các thư viện AI ---
try: import tensorflow as tf
except ImportError: pass

try: from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try: from tensorflow.lite.python.interpreter import Interpreter
    except ImportError: pass

SYSTEM_CLASSES = {
     0: "Belly pain",
     1: "Burping",
     2: "Discomfort",
     3: "Hungry",
     4: "Tired",
}

def extract_features(file_path, target_shape=INPUT_SHAPE):
    try:
        y, sr = librosa.load(file_path, sr=SAMPLE_RATE)

        y_pre = librosa.effects.preemphasis(y, coef=0.90)
        
        # Trích xuất MFCC
        mfccs = librosa.feature.mfcc(y=y_pre, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH, window='hamming')
        
        # Chuẩn hóa (Z-score)
        mean = np.mean(mfccs)
        std = np.std(mfccs)
        mfccs_scaled = (mfccs - mean) / (std + 1e-6)
        
        # Xử lý kích thước (Padding/Truncating)
        target_width = target_shape[1] 
        current_width = mfccs_scaled.shape[1]
        
        if current_width > target_width:
            mfccs_final = mfccs_scaled[:, :target_width]
        else:
            pad_width = target_width - current_width
            mfccs_final = np.pad(mfccs_scaled, ((0, 0), (0, pad_width)), mode='constant')

        return mfccs_final.reshape(target_shape)
    
    except Exception as e:
        print(f"Lỗi khi xử lý file {file_path}: {e}")
        return None

def benchmark_tflite_model(model_path, file_path):
    if not os.path.exists(model_path): return None
    
    interpreter = Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    
    in_details = interpreter.get_input_details()
    out_details = interpreter.get_output_details()
    
    # =========================================================
    # BỘ CHUYỂN ĐỔI QUANTIZATION (INT8 <-> FLOAT32)
    # =========================================================
    input_dtype = in_details[0]['dtype']
    
    # 1. Đọc thông số Quantize của Input
    in_quant = in_details[0].get('quantization_parameters', {})
    in_scale = in_quant['scales'][0] if len(in_quant.get('scales', [])) > 0 else 1.0
    in_zero = in_quant['zero_points'][0] if len(in_quant.get('zero_points', [])) > 0 else 0
    
    # 2. Đọc thông số Dequantize của Output 0 (Nhánh 1)
    out0_quant = out_details[0].get('quantization_parameters', {})
    out0_scale = out0_quant['scales'][0] if len(out0_quant.get('scales', [])) > 0 else 1.0
    out0_zero = out0_quant['zero_points'][0] if len(out0_quant.get('zero_points', [])) > 0 else 0
    
    # 3. Đọc thông số Dequantize của Output 1 (Nhánh 2)
    out1_quant = out_details[1].get('quantization_parameters', {})
    out1_scale = out1_quant['scales'][0] if len(out1_quant.get('scales', [])) > 0 else 1.0
    out1_zero = out1_quant['zero_points'][0] if len(out1_quant.get('zero_points', [])) > 0 else 0
    
    def prepare_input(data):
        if input_dtype == np.int8:
            # Ép Float32 xuống INT8: (Giá trị / Scale) + Zero_point
            quantized = np.round((data / in_scale) + in_zero)
            return np.clip(quantized, -128, 127).astype(np.int8)
        return data.astype(np.float32)
    
    def process_output(output, out_idx):
        if out_details[out_idx]['dtype'] == np.int8:
            scale = out0_scale if out_idx == 0 else out1_scale
            zero = out0_zero if out_idx == 0 else out1_zero
            # Phục hồi INT8 lên Float32: (Giá trị - Zero_point) * Scale
            return (output.astype(np.float32) - zero) * scale
        return output
    # =========================================================
    features = extract_features(file_path)
    if features is None: return None
    input_data = prepare_input(features)
    input_data = np.expand_dims(input_data, axis=0)  # Thêm batch dimension
    interpreter.set_tensor(in_details[0]['index'], input_data)
    interpreter.invoke()
    output0 = interpreter.get_tensor(out_details[0]['index'])
    output1 = interpreter.get_tensor(out_details[1]['index'])
    output0 = process_output(output0, 0)
    output1 = process_output(output1, 1)
    return output0, output1

if __name__ == "__main__":
    model_path = "data/models/multitask_resnet_babycry_int8.tflite"
    file_path = "test_cry.wav"
    results = benchmark_tflite_model(model_path, file_path)
    if results is not None:
        output0, output1 = results
        print("Output Task 1 (Detection):", output0)
        print(f"Output Task 2 (Classification): {SYSTEM_CLASSES.get(np.argmax(output1), 'Unknown')} - ", output1)
    else:
        print("Không thể chạy benchmark do lỗi trích xuất đặc trưng hoặc tải model.")