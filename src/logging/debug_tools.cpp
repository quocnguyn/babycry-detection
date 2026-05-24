#include "logging/debug_tools.hpp"
#include <iostream>
#include <chrono>
#include <optional>

// --- Lấy thời gian ms ---
static double get_now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now().time_since_epoch()).count();
}

// --- ASYNC LOGGER ---
AsyncLogger::AsyncLogger() : queue_(500), is_running_(true) {
    worker_ = std::thread(&AsyncLogger::process, this);
}
AsyncLogger::~AsyncLogger() noexcept {
    is_running_ = false;
    if (worker_.joinable()) worker_.join();
}
void AsyncLogger::process() {
    while (is_running_ || queue_.size() > 0) {
        auto msg = queue_.pop(100);
        if (!msg.has_value()) continue;
		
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
AsyncProfiler::~AsyncProfiler() noexcept {
    is_running_ = false;
    if (hw_thread_.joinable()) hw_thread_.join();
}
float AsyncProfiler::get_temperature() {
    std::ifstream file("/sys/class/thermal/thermal_zone0/temp");
    int temp = 0;
    if (file >> temp) return temp / 1000.0f;
    return 0.0f;
}
float AsyncProfiler::get_ram_usage_mb() {
    std::ifstream file("/proc/self/statm");
    long pages = 0;
    if (file >> pages >> pages) return (pages * 4096.0f) / (1024.0f * 1024.0f);
    return 0.0f;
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
    start_times_[task_name] = std::chrono::high_resolution_clock::now();
}
float AsyncProfiler::end_task(const std::string& task_name) {
    auto end_t = std::chrono::high_resolution_clock::now();
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = start_times_.find(task_name);
    if (it != start_times_.end()) {
		std::chrono::duration<double, std::milli> ms_double = end_t - it->second;
		float latency = static_cast<float>(ms_double.count());
		logger_->info("[Profile] " + task_name + " took " + std::to_string(latency) + " ms");
		start_times_.erase(task_name);
		return latency; // Trả về thời gian đo được
	}
	return 0.0f;
}