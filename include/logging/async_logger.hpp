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

    void process_logs() {
        while (is_running_.load(std::memory_order_relaxed) || log_queue_.size() > 0) {
            auto msg_opt = log_queue_.pop(100);
            if (msg_opt) {
                std::lock_guard<std::mutex> lock(output_mutex_);
                
                std::string formatted = std::string("[") + msg_opt->level + "] " + msg_opt->message + "\n";
                
                // Write to file with smart buffering
                if (log_file_.is_open()) {
                    log_file_ << formatted;
                    
                    // Smart I/O buffering: flush only every LOG_FLUSH_INTERVAL writes
                    // This reduces SD card wear and improves performance on edge devices
                    log_write_count_++;
                    if (log_write_count_ >= LOG_FLUSH_INTERVAL) {
                        log_file_.flush();
                        log_write_count_ = 0;
                    }
                }
                
                // Route to appropriate output stream based on level
                std::string level(msg_opt->level);
                if (level == "INFO" && info_output_) {
                    info_output_->write(formatted);
                } else if (level == "WARN" && warn_output_) {
                    warn_output_->write(formatted);
                } else if (level == "ALERT" && alert_output_) {
                    alert_output_->write(formatted);
                } else if (level == "ERROR" && error_output_) {
                    error_output_->write(formatted);
                }
            }
        }
    }

public:
    AsyncLogger(const std::string& filepath = "debug.log") 
        : log_queue_(2000), is_running_(true) {  // Increased from 1000 for buffering spikes
        log_file_.open(filepath, std::ios::app);
        
        // Default outputs: console for INFO/WARN, stderr for ALERT/ERROR
        info_output_ = std::make_shared<ConsoleOutput>();
        warn_output_ = std::make_shared<ConsoleOutput>();
        alert_output_ = std::make_shared<ErrorConsoleOutput>();  // ALERT goes to stderr by default
        error_output_ = std::make_shared<ErrorConsoleOutput>();
        
        worker_thread_ = std::thread(&AsyncLogger::process_logs, this);
    }

    ~AsyncLogger() {
        is_running_.store(false, std::memory_order_relaxed);
        if (worker_thread_.joinable()) worker_thread_.join();
        if (log_file_.is_open()) log_file_.close();
    }

    void push_log(const char* lvl, std::string_view msg) {
        LogMessage lm;
        std::strncpy(lm.level, lvl, sizeof(lm.level) - 1);
        lm.level[sizeof(lm.level) - 1] = '\0';
        std::strncpy(lm.message, msg.data(), sizeof(lm.message) - 1);
        lm.message[sizeof(lm.message) - 1] = '\0';
        log_queue_.push(lm);
    }

    void info(const std::string& msg) override { push_log("INFO", msg); }
    void warn(const std::string& msg) override { push_log("WARN", msg); }
    void alert(const std::string& msg) override { push_log("ALERT", msg); }
    void error(const std::string& msg) override { push_log("ERROR", msg); }
    
    // Flexible output redirection
    void set_info_output(std::shared_ptr<ILogOutput> output) override {
        std::lock_guard<std::mutex> lock(output_mutex_);
        info_output_ = output;
    }
    
    void set_warn_output(std::shared_ptr<ILogOutput> output) override {
        std::lock_guard<std::mutex> lock(output_mutex_);
        warn_output_ = output;
    }
    
    void set_alert_output(std::shared_ptr<ILogOutput> output) override {
        std::lock_guard<std::mutex> lock(output_mutex_);
        alert_output_ = output;
    }
    
    void set_error_output(std::shared_ptr<ILogOutput> output) override {
        std::lock_guard<std::mutex> lock(output_mutex_);
        error_output_ = output;
    }
};