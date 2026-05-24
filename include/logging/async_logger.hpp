#pragma once
#include "diagnostics.hpp"
#include "../thread_safe_queue.hpp"
#include <thread>
#include <atomic>
#include <string>
#include <iostream>
#include <fstream>
#include <cstring>
#include <memory>
#include <mutex>

struct LogMessage {
    char level[10];
    char message[256];  // Increased from 128 to accommodate longer messages
};

class AsyncLogger : public ILogger {
private:
    ThreadSafeQueue<LogMessage> log_queue_;
    std::atomic<bool> is_running_;
    std::thread worker_thread_;
    std::ofstream log_file_;
    
    // Output streams for different log levels
    std::shared_ptr<ILogOutput> info_output_;
    std::shared_ptr<ILogOutput> warn_output_;
    std::shared_ptr<ILogOutput> alert_output_;
    std::shared_ptr<ILogOutput> error_output_;
    std::mutex output_mutex_;
    
    // Smart I/O buffering: flush only every N writes to protect SD card
    static constexpr int LOG_FLUSH_INTERVAL = 10;  // Flush every 10 log messages
    int log_write_count_ = 0;  // Counter for buffered writes

    void process_logs();

public:
    explicit AsyncLogger(const std::string& filepath = "debug.log");
    ~AsyncLogger();

    void push_log(const char* lvl, std::string_view msg);
    
    void info(const std::string& msg) override;
    void warn(const std::string& msg) override;
    void alert(const std::string& msg) override;
    void error(const std::string& msg) override;
    
    // Flexible output redirection
    void set_info_output(std::shared_ptr<ILogOutput> output) override;
    void set_warn_output(std::shared_ptr<ILogOutput> output) override;
    void set_alert_output(std::shared_ptr<ILogOutput> output) override;
    void set_error_output(std::shared_ptr<ILogOutput> output) override;
};