#pragma once
#include "diagnostics_interfaces.hpp"
#include <thread>
#include <atomic>
#include <string>
#include <fstream>
#include <chrono>
#include <map>
#include <mutex>

class AsyncProfiler : public IProfiler {
private:
    std::atomic<bool> is_running_;
    std::thread hw_thread_;
    std::ofstream hw_log_file_;
    double interval_;

    std::map<std::string, double> task_start_times_;
    std::mutex task_mutex_;

    double get_temperature();
    double get_ram_usage_mb();
    void hardware_monitor_loop();
    double get_now_ms();

public:
    AsyncProfiler(const std::string& hw_log_path, double interval_sec = 2.0);
    ~AsyncProfiler();

    void start_task(std::string_view task_name) override;
    void end_task(std::string_view task_name) override;
    void log_metric(std::string_view metric_name, double value) override;
};