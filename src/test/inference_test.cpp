#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include "inference_engine.hpp"

// 1. Cấu hình tham số
const std::string MODEL_PATH = "/home/admin/Documents/cry-project/test_tflite/data/models/multitask_resnet_babycry_int8.tflite"; 
const size_t INPUT_SIZE = 656; 

int main() {
    // 2. Khởi tạo Engine với Cấu hình (EngineConfig)
    std::cout << "Đang tải mô hình..." << std::endl;
    EngineConfig config;
    config.num_threads = 1; // Khóa 1 luồng cho Cortex-A76 (Zero Context Switching)
    
    InferenceEngine engine(MODEL_PATH, config);
    if (!engine.is_ready()) {
        std::cerr << "Lỗi: Không thể khởi tạo InferenceEngine!" << std::endl;
        return -1;
    }

    // 3. Tạo Dummy Data
    std::vector<float> dummy_features(INPUT_SIZE, 0.5f);

    // 4. Quá trình Warm-up (Khởi động bộ nhớ cache và XNNPACK)
    std::cout << "Đang chạy warm-up (5 lần)..." << std::endl;
    for (int i = 0; i < 5; ++i) {
        engine.predict(dummy_features);
    }

    // 5. Đo lường thời gian suy luận trung bình qua 50.000 mẫu
    const int NUM_ITERATIONS = 50000;
    std::cout << "Bắt đầu đo lường hiệu năng (" << NUM_ITERATIONS << " lần)..." << std::endl;
    
    // Ghi nhận thời điểm bắt đầu
    auto start_time = std::chrono::high_resolution_clock::now();
    
    // Khai báo con trỏ để lưu trữ tham chiếu đến kết quả (Zero-copy)
    const std::vector<std::vector<float>>* final_results = nullptr;
    
    // Vòng lặp chính - Cực kỳ tinh khiết, không cấp phát bộ nhớ động
    for (int i = 0; i < NUM_ITERATIONS; ++i) {
        final_results = engine.predict(dummy_features);
    }
    
    // Ghi nhận thời điểm kết thúc
    auto end_time = std::chrono::high_resolution_clock::now();

    // 6. Tính toán kết quả
    auto total_duration_us = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count();
    
    double avg_duration_us = static_cast<double>(total_duration_us) / NUM_ITERATIONS;
    double avg_duration_ms = avg_duration_us / 1000.0;

    // 7. In kết quả tổng hợp
    std::cout << "----------------------------------------" << std::endl;
    std::cout << "Tổng thời gian (" << NUM_ITERATIONS << " mẫu): " << total_duration_us / 1000.0 << " ms" << std::endl;
    std::cout << "Thời gian xử lý TRUNG BÌNH 1 mẫu: " << std::fixed << std::setprecision(2) << avg_duration_us << " us (" 
              << std::fixed << std::setprecision(4) << avg_duration_ms << " ms)" << std::endl;
    std::cout << "----------------------------------------" << std::endl;

    // 8. In thử output ở vòng lặp cuối cùng để kiểm tra tính hợp lệ
    // Vì final_results là con trỏ, ta cần kiểm tra nullptr trước khi truy xuất
    if (final_results != nullptr && !final_results->empty()) {
        std::cout << "Kết quả dự đoán (Task 0) của mẫu cuối: ";
        for (float prob : (*final_results)[0]) {
            std::cout << std::fixed << std::setprecision(4) << prob << " ";
        }
        std::cout << std::endl;
    } else {
        std::cerr << "Cảnh báo: Không nhận được kết quả dự đoán hợp lệ! (Check input size hoặc model path)" << std::endl;
    }

    return 0;
}