import librosa
import numpy as np

# --- THÔNG SỐ CẤU HÌNH (Phải khớp với C++) ---
SR = 16000
N_FFT = 800
N_MELS = 40
N_MFCC = 16

def array_to_cpp_string(name, matrix):
    """Hàm biến ma trận Numpy thành mảng hằng số C++ 1 chiều"""
    flat_array = matrix.flatten()
    lines = []
    lines.append(f"// Kích thước: {matrix.shape} -> {len(flat_array)} phần tử")
    lines.append(f"const float {name}[{len(flat_array)}] = {{")
    
    # In mỗi dòng 8 số float cho dễ nhìn
    for i in range(0, len(flat_array), 8):
        chunk = flat_array[i:i+8]
        # Ép kiểu float 32-bit với 8 chữ số thập phân, thêm hậu tố 'f'
        line = "    " + ", ".join([f"{x:.8e}f" for x in chunk]) + ","
        lines.append(line)
        
    lines.append("};")
    return "\n".join(lines)

print("Đang tính toán Mel Filterbank...")
# 1. Khởi tạo Mel Filterbank (librosa hỗ trợ từ rất lâu)
mel_basis = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS)

print("Đang tính toán DCT Matrix...")
# 2. Khởi tạo ma trận DCT bằng Toán học (Khớp 100% mọi phiên bản)
dct_basis = np.zeros((N_MFCC, N_MELS), dtype=np.float32)
factor = np.pi / N_MELS
for k in range(N_MFCC):
    norm = np.sqrt(1.0 / N_MELS) if k == 0 else np.sqrt(2.0 / N_MELS)
    for n in range(N_MELS):
        dct_basis[k, n] = norm * np.cos(factor * k * (n + 0.5))

print("Đang xuất ra file dsp_constants.h...")
# 3. Ghi ra file C++
with open("dsp_constants.h", "w", encoding="utf-8") as f:
    f.write("#pragma once\n\n")
    f.write("// FILE TẠO TỰ ĐỘNG BẰNG PYTHON - KHÔNG SỬA THỦ CÔNG\n")
    f.write("// Ma trận Mel & DCT đã được đóng băng (Baking) cho Edge AI\n\n")
    f.write("namespace DSPWeights {\n\n")
    
    f.write(array_to_cpp_string("PRECOMPUTED_MEL_FILTERBANK", mel_basis))
    f.write("\n\n")
    
    f.write(array_to_cpp_string("PRECOMPUTED_DCT_MATRIX", dct_basis))
    f.write("\n\n}\n")

print("Hoàn tất! File dsp_constants.h đã sẵn sàng.")