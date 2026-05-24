#pragma once
#include "thread_safe_queue.hpp"
#include "logging/diagnostics.hpp"
#include <thread>
#include <atomic>
#include <string>
#include <vector>
#include <deque>
#include <chrono>

struct OutputData {
    float audio_capture_time_ms;  // Actual audio capture latency (measured in real-time)
    float dsp_latency_ms;         // DSP processing latency
    float mfcc_latency_ms;        // MFCC extraction latency
    float infer_time_ms;          // AI Inference latency
    std::chrono::time_point<std::chrono::steady_clock> capture_timestamp;  // Steady clock timestamp when audio frame captured
    std::string status;
    float prob;
    std::string diagnosis;
    float diag_prob;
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
    
    std::vector<float> audio_latencies, mfcc_latencies, infer_latencies, e2e_latencies;
    int sample_count = 0;
    std::deque<float> cry_timestamps;
    std::shared_ptr<ILogger> logger_;
    std::shared_ptr<IProfiler> profiler_;

    // --- CƠ CHẾ LỌC NHIỄU (DECOUPLED) ---
    bool enable_filtering_; // Cờ bật/tắt Hysteresis & EMA
    bool enable_sliding_window_ = true; // Cờ bật/tắt cửa sổ trượt (dựa trên số lượng khung khóc trong cửa sổ thời gian)
    float smoothed_prob = 0.0f;
    bool is_crying_state = false;
    
    // Smart I/O buffering: flush only every N writes to protect SD card
    static constexpr int FLUSH_INTERVAL = 10;  // Flush every 10 writes
    int write_count_ = 0;  // Counter for buffered writes

    void run();

public:
    // Thêm enable_filtering vào hàm khởi tạo (Mặc định là false để test raw)
    OutputThread(
        ThreadSafeQueue<OutputData>& output_queue,
        std::atomic<bool>& stop_event,
		const OutputConfig& config,
        std::shared_ptr<ILogger> logger,
        std::shared_ptr<IProfiler> profiler
    );
    void start();
    void join();
};