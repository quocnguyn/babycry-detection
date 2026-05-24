#include "logging/async_profiler.hpp"
#include <utility>
#include <ctime>

// --- HELPER FUNCTIONS ---

inline static void write_to_file(std::ofstream& file, const char message[512], int& write_count, int flush_interval) {
	if (not file.is_open()) return;
	file << message;
	if (++write_count < flush_interval) return;
	file.flush();
	write_count = 0;
}

// ------------------------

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

double AsyncProfiler::get_now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now().time_since_epoch()).count();
}

std::string AsyncProfiler::get_formatted_timestamp() {
    auto now = std::chrono::system_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
    auto timer = std::chrono::system_clock::to_time_t(now);
    std::tm bt = *std::localtime(&timer);

    std::ostringstream oss;
    oss << std::put_time(&bt, "%H:%M:%S") << '.' << std::setfill('0') << std::setw(3) << ms.count();
    return oss.str();
}

void AsyncProfiler::hardware_monitor_loop() {
    while (is_running_.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<int>(interval_ * 1000)));
    }
}

AsyncProfiler::AsyncProfiler(const std::string& csv_path, double interval_sec)
    : is_running_(true), interval_(interval_sec) {
    hw_log_file_.open(csv_path, std::ios::out);
    if (hw_log_file_.is_open()) {
        // Header: Timestamp, Audio, DSP, MFCC, AI_Inference, E2E, RAM_MB, Temp_C
        hw_log_file_ << "Timestamp,Audio_ms,DSP_ms,MFCC_ms,AI_Inference_ms,E2E_ms,RAM_MB,Temp_C\n";
        hw_log_file_.flush();
    }
    hw_thread_ = std::thread(&AsyncProfiler::hardware_monitor_loop, this);
}

AsyncProfiler::~AsyncProfiler() {
    is_running_.store(false, std::memory_order_relaxed);
    if (hw_thread_.joinable()) hw_thread_.join();
    if (hw_log_file_.is_open()) hw_log_file_.close();
}

void AsyncProfiler::start_task(const std::string& task_name) {
    std::lock_guard<std::mutex> lock(task_mutex_);
    task_start_times_[task_name] = get_now_ms();
}

float AsyncProfiler::end_task(const std::string& task_name) {
    auto end_time = get_now_ms();
    std::lock_guard<std::mutex> lock(task_mutex_);
    auto it = task_start_times_.find(task_name);
	
    if (it == task_start_times_.end()) return 0.0f;

	float latency_ms = static_cast<float>(end_time - it->second);
	task_start_times_.erase(it);
	return latency_ms;
}

void AsyncProfiler::log_profiler_data(float audio_latency_ms, float dsp_latency_ms, float mfcc_latency_ms,
                                      float ai_latency_ms, float e2e_latency_ms) {
    std::lock_guard<std::mutex> lock(task_mutex_);

	char logbuf[512];
	snprintf(logbuf, sizeof(logbuf), "%s,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.1f\n",
			 get_formatted_timestamp().c_str(),
			 audio_latency_ms, dsp_latency_ms, mfcc_latency_ms, ai_latency_ms, e2e_latency_ms,
			 get_ram_usage_mb(), get_temperature());

	write_to_file(hw_log_file_, logbuf, profiler_write_count_, PROFILER_FLUSH_INTERVAL);
}
