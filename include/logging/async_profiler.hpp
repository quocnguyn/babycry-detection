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

    double get_temperature() {
        std::ifstream file("/sys/class/thermal/thermal_zone0/temp");
        int temp = 0;
        if (file >> temp) return temp / 1000.0;
        return 0.0;
    }

    double get_ram_usage_mb() {
        std::ifstream file("/proc/self/statm");
        long pages = 0;
        if (file >> pages >> pages) return (pages * 4096.0) / (1024.0 * 1024.0);
        return 0.0;
    }

    double get_now_ms() {
        return std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now().time_since_epoch()).count();
    }

    std::string get_formatted_timestamp() {
        auto now = std::chrono::system_clock::now();
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
        auto timer = std::chrono::system_clock::to_time_t(now);
        std::tm bt = *std::localtime(&timer);

        std::ostringstream oss;
        oss << std::put_time(&bt, "%H:%M:%S") << '.' << std::setfill('0') << std::setw(3) << ms.count();
        return oss.str();
    }

    void hardware_monitor_loop() {
        while (is_running_.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<int>(interval_ * 1000)));
        }
    }

public:
    AsyncProfiler(const std::string& csv_path = "profiler.csv", double interval_sec = 2.0)
        : is_running_(true), interval_(interval_sec) {
        hw_log_file_.open(csv_path, std::ios::out);
        if (hw_log_file_.is_open()) {
            // Header: Timestamp, Audio, DSP, MFCC, AI_Inference, E2E, RAM_MB, Temp_C
            hw_log_file_ << "Timestamp,Audio_ms,DSP_ms,MFCC_ms,AI_Inference_ms,E2E_ms,RAM_MB,Temp_C\n";
            hw_log_file_.flush();
        }
        hw_thread_ = std::thread(&AsyncProfiler::hardware_monitor_loop, this);
    }

    ~AsyncProfiler() {
        is_running_.store(false, std::memory_order_relaxed);
        if (hw_thread_.joinable()) hw_thread_.join();
        if (hw_log_file_.is_open()) hw_log_file_.close();
    }

    void start_task(const std::string& task_name) override {
        std::lock_guard<std::mutex> lock(task_mutex_);
        task_start_times_[task_name] = get_now_ms();
    }

    float end_task(const std::string& task_name) override {
        auto end_time = get_now_ms();
        std::lock_guard<std::mutex> lock(task_mutex_);
        auto it = task_start_times_.find(task_name);
        if (it != task_start_times_.end()) {
            float latency_ms = static_cast<float>(end_time - it->second);
            task_start_times_.erase(it);
            return latency_ms;
        }
        return 0.0f;
    }

    // Log complete profiler data (all latencies + hardware metrics)
    void log_profiler_data(float audio_latency_ms, float dsp_latency_ms, float mfcc_latency_ms,
                          float ai_latency_ms, float e2e_latency_ms) override {
        std::lock_guard<std::mutex> lock(task_mutex_);
        if (hw_log_file_.is_open()) {
            hw_log_file_ << std::fixed << std::setprecision(4)
                        << get_formatted_timestamp() << ","
                        << audio_latency_ms << ","
                        << dsp_latency_ms << ","
                        << mfcc_latency_ms << ","
                        << ai_latency_ms << ","
                        << e2e_latency_ms << ","
                        << std::setprecision(2)
                        << get_ram_usage_mb() << ","
                        << std::setprecision(1)
                        << get_temperature() << "\n";
            
            // Smart I/O buffering: flush only every PROFILER_FLUSH_INTERVAL writes
            // This reduces SD card wear and improves performance on edge devices
            profiler_write_count_++;
            if (profiler_write_count_ >= PROFILER_FLUSH_INTERVAL) {
                hw_log_file_.flush();
                profiler_write_count_ = 0;
            }
        }
    }
};