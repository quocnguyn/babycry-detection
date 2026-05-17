#include "preprocessing/mfcc.hpp"
#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <iomanip>

int main() {
    MFCCPreprocessor::InitParameters params;
    MFCCPreprocessor mfcc(params);
    FeatureWindow window(41, 16); // Buffer 41 frames, mỗi frame 16 Mels

    // Tạo một chunk âm thanh giả (25ms = 400 mẫu ở 16kHz)
    std::vector<float> audio_chunk(400, 0.01f); 

    std::cout << "=== KHOI DONG BENCHMARK DSP ===" << std::endl;

    // ==========================================
    // PHA 1: WARM-UP (Điền đầy 40 frames đầu tiên)
    // ==========================================
    auto start_warmup = std::chrono::high_resolution_clock::now();
    
    for (int i = 0; i < 40; ++i) {
        std::vector<float> features = mfcc.extract_features(audio_chunk);
        window.push_frame(features);
    }
    
    auto end_warmup = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> warmup_time = end_warmup - start_warmup;

    std::cout << "[PHA 1] WARM-UP (40 frames)" << std::endl;
    std::cout << "- Tong thoi gian   : " << warmup_time.count() << " ms" << std::endl;
    std::cout << "- Thoi gian/frame  : " << warmup_time.count() / 40.0 << " ms" << std::endl;
    std::cout << "- is_ready()       : " << (window.is_ready() ? "True" : "False") << "\n" << std::endl;

    // ==========================================
    // PHA 2: STEADY STATE (Buffer đã đầy, liên tục pop/push/chuẩn hóa)
    // ==========================================
    const int STEADY_ITERATIONS = 10000; // Chạy 10,000 lần để lấy trung bình cực chuẩn
    
    auto start_steady = std::chrono::high_resolution_clock::now();
    
    for (int i = 0; i < STEADY_ITERATIONS; ++i) {
        // 1. Trích xuất đặc trưng cho frame mới (Frame thứ 41+)
        std::vector<float> features = mfcc.extract_features(audio_chunk);
        
        // 2. Đẩy vào Ring Buffer (Sẽ tự động đẩy frame cũ nhất ra)
        window.push_frame(features);
        
        // 3. Lấy Tensor đã chuẩn hóa (CMVN) sẵn sàng nạp cho TFLite
        if (window.is_ready()) {
            const float *tensor_input = window.get_normalized_tensor();
            
            // Ép compiler không tối ưu bỏ (optimize out) biến tensor_input
            asm volatile("" : : "r,m"(tensor_input) : "memory"); 
        }
    }
    
    auto end_steady = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> steady_time = end_steady - start_steady;

    std::cout << "[PHA 2] STEADY STATE (" << STEADY_ITERATIONS << " frames)" << std::endl;
    std::cout << "- Tong thoi gian   : " << steady_time.count() << " ms" << std::endl;
    std::cout << "- Thoi gian/frame  : " << steady_time.count() / STEADY_ITERATIONS << " ms\n" << std::endl;

    return 0;
}