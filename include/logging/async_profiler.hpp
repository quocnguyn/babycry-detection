#pragma once
#include "diagnostics.hpp"
#include <thread>
#include <atomic>
#include <string>
#include <fstream>
#include <chrono>
#include <map>
#include <mutex>
#include <memory>
#include <iomanip>
#include <sstream>

class AsyncProfiler : public IProfiler {
private:
    std::atomic<bool> is_running_;
    std::thread hw_thread_;
    std::ofstream hw_log_file_;
    double interval_;

    std::map<std::string, double> task_start_times_;
    std::mutex task_mutex_;
    std::shared_ptr<ILogger> logger_;
    
    // Smart I/O buffering: flush only every N writes to protect SD card
    static constexpr int PROFILER_FLUSH_INTERVAL = 10;  // Flush every 10 profiler writes
    int profiler_write_count_ = 0;  // Counter for buffered writes

    double get_temperature();
    double get_ram_usage_mb();
    double get_now_ms();
    std::string get_formatted_timestamp();
    void hardware_monitor_loop();

public:
    explicit AsyncProfiler(const std::string& csv_path = "profiler.csv", double interval_sec = 2.0);
    ~AsyncProfiler();

    void start_task(const std::string& task_name) override;
    float end_task(const std::string& task_name) override;
    void log_profiler_data(float audio_latency_ms, float dsp_latency_ms, float mfcc_latency_ms,
                          float ai_latency_ms, float e2e_latency_ms) override;
};