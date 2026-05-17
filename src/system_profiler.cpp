// --- system_profiler.cpp ---
#include "system_profiler.hpp"
#include <iostream>
#include <fstream>
#include <chrono>

SystemProfilerThread::SystemProfilerThread(std::atomic<bool>& stop_event, double interval, std::string log_file)
    : stop_event_(stop_event), interval_(interval), log_file_(log_file) {
    std::ofstream file(log_file_, std::ios::out);
    if (file.is_open()) file << "Timestamp,RAM_MB,Temp_C\n";
}

double SystemProfilerThread::get_temperature() {
    std::ifstream file("/sys/class/thermal/thermal_zone0/temp");
    int temp = 0;
    if (file >> temp) return temp / 1000.0;
    return 0.0;
}

double SystemProfilerThread::get_ram_usage_mb() {
    std::ifstream file("/proc/self/statm");
    long pages = 0;
    if (file >> pages >> pages) return (pages * 4096.0) / (1024.0 * 1024.0); // Assuming 4KB pages
    return 0.0;
}

void SystemProfilerThread::run() {
    std::cout << "[PROFILER] Starting profiler...\n";
    std::ofstream file(log_file_, std::ios::app);

    while (!stop_event_.load()) {
        if (file.is_open()) {
            file << "Time," << get_ram_usage_mb() << "," << get_temperature() << "\n";
            file.flush();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<int>(interval_ * 1000)));
    }
}

void SystemProfilerThread::start() { thread_ = std::thread(&SystemProfilerThread::run, this); }
void SystemProfilerThread::join() { if (thread_.joinable()) thread_.join(); }