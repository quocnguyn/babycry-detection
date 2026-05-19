#pragma once
#include "diagnostics_interfaces.hpp"
#include "thread_safe_queue.hpp"
#include <thread>
#include <atomic>
#include <string>
#include <iostream>
#include <fstream>
#include <cstring>

struct LogMessage {
    char level[10];
    char message[128]; 
};

class AsyncLogger : public ILogger {
private:
    ThreadSafeQueue<LogMessage> log_queue_;
    std::atomic<bool> is_running_;
    std::thread worker_thread_;
    std::ofstream log_file_;

    void process_logs() {
        while (is_running_.load(std::memory_order_relaxed) || log_queue_.size() > 0) {
            auto msg_opt = log_queue_.pop(100);
            if (msg_opt) {
                std::cout << "[" << msg_opt->level << "] " << msg_opt->message << "\n";
                if(log_file_.is_open()) {
                    log_file_ << "[" << msg_opt->level << "] " << msg_opt->message << "\n";
                }
            }
        }
    }

public:
    AsyncLogger(const std::string& filepath) : log_queue_(1000), is_running_(true) {
        log_file_.open(filepath, std::ios::app);
        worker_thread_ = std::thread(&AsyncLogger::process_logs, this);
    }

    ~AsyncLogger() {
        is_running_.store(false, std::memory_order_relaxed);
        if (worker_thread_.joinable()) worker_thread_.join();
    }

    void push_log(const char* lvl, std::string_view msg) {
        LogMessage lm;
        std::strncpy(lm.level, lvl, sizeof(lm.level) - 1);
        lm.level[sizeof(lm.level) - 1] = '\0';
        std::strncpy(lm.message, msg.data(), sizeof(lm.message) - 1);
        lm.message[sizeof(lm.message) - 1] = '\0';
        log_queue_.push(lm);
    }

    void info(std::string_view msg) override { push_log("INFO", msg); }
    void warn(std::string_view msg) override { push_log("WARN", msg); }
    void error(std::string_view msg) override { push_log("ERROR", msg); }
};