#pragma once
#include "diagnostics.hpp"
#include "../thread_safe_queue.hpp"
#include <thread>
#include <atomic>
#include <fstream>
#include <map>
#include <mutex>

struct LogMessage {
    std::string level;
    std::string msg;
};

class AsyncLogger : public ILogger {
private:
    ThreadSafeQueue<LogMessage> queue_;
    std::atomic<bool> is_running_;
    std::thread worker_;
    void process();

public:
    AsyncLogger();
    ~AsyncLogger() noexcept;
    void info(const std::string& msg) override;
    void warn(const std::string& msg) override;
    void error(const std::string& msg) override;
    bool is_enabled() const override;
};

class AsyncProfiler : public IProfiler {
private:
    std::atomic<bool> is_running_;
    std::thread hw_thread_;
    std::ofstream hw_file_;
    std::map<std::string, std::chrono::high_resolution_clock::time_point> start_times_;
    std::mutex mtx_;
    std::shared_ptr<ILogger> logger_; // Gắn logger để in latency
    void hw_loop();
    float get_temperature();
    float get_ram_usage_mb();

public:
    AsyncProfiler(std::shared_ptr<ILogger> logger);
    ~AsyncProfiler() noexcept;
    void start_task(const std::string& task_name) override;
    float end_task(const std::string& task_name) override;
};