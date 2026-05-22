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

struct OutputConfig {
	bool enable_filtering;
	bool enable_sliding_window;
	std::string log_file;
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

    // --- CƠ CHẾ LỌC NHIỄU (DECOUPLED) ---
    bool enable_filtering_; // Cờ bật/tắt Hysteresis & EMA
    bool enable_sliding_window_ = true; // Cờ bật/tắt cửa sổ trượt (dựa trên số lượng khung khóc trong cửa sổ thời gian)
    double smoothed_prob = 0.0;
    bool is_crying_state = false;

    void run();

public:
    // Thêm enable_filtering vào hàm khởi tạo (Mặc định là false để test raw)
    OutputThread(
        ThreadSafeQueue<OutputData>& output_queue,
        std::atomic<bool>& stop_event,
		const OutputConfig& config,
        std::shared_ptr<ILogger> logger
    );
    void start();
    void join();
};