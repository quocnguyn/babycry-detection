#pragma once
#include "thread_safe_queue.hpp"
#include "logging/diagnostics.hpp"
#include <thread>
#include <atomic>
#include <string>
#include <vector>
#include <deque>

struct OutputData {
    double audio_time_ms;
    double mfcc_time_ms;
    double infer_time_ms;
    double capture_time;
    std::string status;
    double prob;
    std::string diagnosis;
    double diag_prob;
};

class OutputThread {
private:
    ThreadSafeQueue<OutputData>& output_queue_;
    std::atomic<bool>& stop_event_;
    std::string log_file_;
    std::thread thread_;
    
    std::vector<double> audio_latencies, mfcc_latencies, infer_latencies, e2e_latencies;
    int sample_count = 0;
    std::deque<double> cry_timestamps;
    std::shared_ptr<ILogger> logger_;
    
    // --- THÔNG SỐ CẢNH BÁO ---
    const double TIME_WINDOW_SEC = 4.0;
    const size_t MIN_FRAMES_ALERT = 3;

    // --- CƠ CHẾ LỌC NHIỄU (DECOUPLED) ---
    bool enable_filtering_; // Cờ bật/tắt Hysteresis & EMA
    bool enable_alerts_ = true; // Cờ bật/tắt cảnh báo (dựa trên số lượng khung khóc trong cửa sổ thời gian)
    double smoothed_prob = 0.0;
    bool is_crying_state = false;
    
    // Bạn có thể hạ các ngưỡng này xuống nếu hệ thống quá khắt khe
    const double ALPHA_SMOOTH = 0.5;       // Tăng lên 0.5 để bớt "lì", phản ứng nhanh hơn với AI
    const double THRESHOLD_TRIGGER = 0.5; // Hạ từ 0.65 xuống 0.60
    const double THRESHOLD_RELEASE = 0.3; // Hạ từ 0.45 xuống 0.40

    void run();

public:
    // Thêm enable_filtering vào hàm khởi tạo (Mặc định là false để test raw)
    OutputThread(
        ThreadSafeQueue<OutputData>& output_queue,
        std::atomic<bool>& stop_event, std::string log_file,
        bool enable_filtering, bool enable_alerts,
        std::shared_ptr<ILogger> logger
    );
    void start();
    void join();
};