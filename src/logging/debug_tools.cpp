#include "logging/debug_tools.hpp"
#include <iostream>
#include <chrono>

// --- Lấy thời gian ms ---
static double get_now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now().time_since_epoch()).count();
}

// --- ASYNC LOGGER ---
AsyncLogger::AsyncLogger() : queue_(500), is_running_(true) {
    worker_ = std::thread(&AsyncLogger::process, this);
}
AsyncLogger::~AsyncLogger() {
    is_running_ = false;
    if (worker_.joinable()) worker_.join();
}
void AsyncLogger::process() {
    while (is_running_ || queue_.size() > 0) {
        auto msg = queue_.pop(100);
        if (msg) {
            // Khai báo mã màu ANSI
            std::string color_start = "";
            const std::string color_reset = "\033[0m";

            // Chọn màu dựa trên Level
            if (msg->level == "INFO") {
                color_start = "\033[1;36m"; // Màu Cyan (Xanh lơ) cho INFO
            } else if (msg->level == "WARN") {
                color_start = "\033[1;33m"; // Màu Vàng cho WARN
            } else if (msg->level == "ERROR") {
                color_start = "\033[1;31m"; // Màu Đỏ cho ERROR
            }

            // In ra Console CÓ MÀU
            std::cout << color_start << "[" << msg->level << "] " << msg->msg << color_reset << "\n";
            
            // Ghi ra file KHÔNG CÓ MÀU (để file log không bị dính ký tự lạ)
            // if(log_file_.is_open()) log_file_ << "[" << msg->level << "] " << msg->msg << "\n";
        }
    }
}
void AsyncLogger::info(const std::string& msg) { queue_.push({"INFO", msg}); }
void AsyncLogger::warn(const std::string& msg) { queue_.push({"WARN", msg}); }
void AsyncLogger::error(const std::string& msg) { queue_.push({"ERROR", msg}); }
bool AsyncLogger::is_enabled() const { return true; }
// --- ASYNC PROFILER ---
AsyncProfiler::AsyncProfiler(std::shared_ptr<ILogger> logger) 
    : is_running_(true), logger_(logger) {
    hw_file_.open("profiler_hw.csv");
    if (hw_file_.is_open()) hw_file_ << "Time,RAM_MB,Temp_C\n";
    hw_thread_ = std::thread(&AsyncProfiler::hw_loop, this);
}
AsyncProfiler::~AsyncProfiler() {
    is_running_ = false;
    if (hw_thread_.joinable()) hw_thread_.join();
}
double AsyncProfiler::get_temperature() {
    std::ifstream file("/sys/class/thermal/thermal_zone0/temp");
    int temp = 0;
    if (file >> temp) return temp / 1000.0;
    return 0.0;
}
double AsyncProfiler::get_ram_usage_mb() {
    std::ifstream file("/proc/self/statm");
    long pages = 0;
    if (file >> pages >> pages) return (pages * 4096.0) / (1024.0 * 1024.0);
    return 0.0;
}
void AsyncProfiler::hw_loop() {
    while (is_running_) {
        // Mock hardware read (sử dụng logic get_temperature cũ của bạn ở đây)
        if (hw_file_.is_open()) hw_file_ << get_now_ms() << "," << get_ram_usage_mb() << "," << get_temperature() << "\n";
        std::this_thread::sleep_for(std::chrono::seconds(2));
    }
}
void AsyncProfiler::start_task(const std::string& task_name) {
    std::lock_guard<std::mutex> lock(mtx_);
    start_times_[task_name] = get_now_ms();
}
double AsyncProfiler::end_task(const std::string& task_name) {
    double end_t = get_now_ms();
    std::lock_guard<std::mutex> lock(mtx_);
    if (start_times_.count(task_name)) {
        double latency = end_t - start_times_[task_name];
        logger_->info("[Profile] " + task_name + " took " + std::to_string(latency) + " ms");
        start_times_.erase(task_name);
        return latency; // Trả về thời gian đo được
    }
    return 0.0;
}