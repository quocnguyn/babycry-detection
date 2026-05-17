#pragma once
#include <thread>
#include <atomic>
#include <string>

class SystemProfilerThread {
private:
    std::atomic<bool>& stop_event_;
    double interval_;
    std::string log_file_;
    std::thread thread_;
    
    double get_temperature();
    double get_ram_usage_mb();
    void run();

public:
    SystemProfilerThread(std::atomic<bool>& stop_event, double interval, std::string log_file);
    void start();
    void join();
};