#include "output_handler.hpp"
#include "config.hpp"
#include <iostream>
#include <fstream>
#include <iomanip>
#include <chrono>

std::string getFormattedTimestamp() {
    auto now = std::chrono::system_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
    auto timer = std::chrono::system_clock::to_time_t(now);
    std::tm bt = *std::localtime(&timer);

    std::ostringstream oss;
    oss << std::put_time(&bt, "%H:%M:%S") << '.' << std::setfill('0') << std::setw(3) << ms.count();
    return oss.str();
}

float getPerfCounterSec() {
    auto now = std::chrono::high_resolution_clock::now();
    auto duration = now.time_since_epoch();
    return std::chrono::duration<float>(duration).count();
}

// Cập nhật Constructor nhận thêm cờ enable_filtering và enable_alerts
OutputThread::OutputThread(
    ThreadSafeQueue<OutputData>& output_queue, std::atomic<bool>& stop_event,
    const OutputConfig& config, std::shared_ptr<ILogger> logger, std::shared_ptr<IProfiler> profiler
) : output_queue_(output_queue), stop_event_(stop_event),
	log_file_(config.log_file), enable_filtering_(config.enable_filtering), 
	enable_sliding_window_(config.enable_sliding_window), logger_(logger), profiler_(profiler)
{
    
    std::ofstream file(log_file_, std::ios::out);
    if (file.is_open()) {
        // Thêm cột Smoothed_Prob để dễ debug trong file CSV
        file << "Timestamp,Status,Raw_Prob,Smoothed_Prob,Diagnosis,Audio_ms,MFCC_ms,Infer_ms,End2End_ms\n";
        file.close();
    } else {
        logger_->error("Could not create log file: " + log_file_);
    }
}

void OutputThread::run() {
    logger_->info("Starting output module...");

    logger_->info("         - Sliding Window Logic (" + std::to_string(Config::Output::MIN_FRAMES_ALERT) + " frames / " + std::to_string(Config::Output::TIME_WINDOW_SEC) + "s): " + std::string(enable_sliding_window_ ? "ON" : "OFF") + "\n");
    logger_->info("         - Advanced Filtering (EMA+Hysteresis): " + std::string(enable_filtering_ ? "ON" : "OFF") + "\n");

    std::ofstream file(log_file_, std::ios::app);

    while (!stop_event_.load()) {
        auto opt_res = output_queue_.pop(1000); 
        if (!opt_res) continue;

        OutputData res = opt_res.value();
        float current_time = getPerfCounterSec();

        // =================================================================
        // LOGIC QUYẾT ĐỊNH TRẠNG THÁI KHÓC/NÍN (DECOUPLED)
        // =================================================================
        if (enable_filtering_) {
            // 1. Chạy qua bộ lọc nếu được kích hoạt
            smoothed_prob = Config::Output::ALPHA_SMOOTH * (res.prob - smoothed_prob) + smoothed_prob;

            if (!is_crying_state && smoothed_prob >= Config::Output::THRESHOLD_TRIGGER) {
                is_crying_state = true;  
            } 
            else if (is_crying_state && smoothed_prob <= Config::Output::THRESHOLD_RELEASE) {
                is_crying_state = false; 
            }
            res.status = is_crying_state ? "Crying" : "Normal";
        } 
        else {
            // 2. Chạy thô (Raw Mode) - Quyết định ngay bằng ngưỡng 0.5 cơ bản
            smoothed_prob = res.prob; // Ghi log bằng raw prob luôn
            res.status = (res.prob >= Config::Output::THRESHOLD_TRIGGER) ? "Crying" : "Normal";
        }
        
        // =================================================================

        // Calculate E2E latency using steady_clock for precision
        // This avoids the clock source mismatch (system_clock epoch) and precision loss (float)
        auto now = std::chrono::steady_clock::now();
        float e2e_latency = std::chrono::duration<float, std::milli>(now - res.capture_timestamp).count();

        if (file.is_open()) {
            file << std::fixed << std::setprecision(4)
                 << getFormattedTimestamp() << ","
                 << res.status << ","
                 << res.prob << ","           // Xác suất thô từ mô hình AI
                 << smoothed_prob << ","      // Xác suất sau khi đi qua EMA
                 << res.diagnosis << ","
                 << std::setprecision(2)
                 << res.dsp_latency_ms << ","
                 << res.mfcc_latency_ms << ","
                 << res.infer_time_ms << ","
                 << e2e_latency << "\n";
            
            // Smart I/O buffering: flush only every FLUSH_INTERVAL writes
            // This reduces SD card wear and improves performance on edge devices
            write_count_++;
            if (write_count_ >= FLUSH_INTERVAL) {
                file.flush();
                write_count_ = 0;
            }
        }

        // Log profiler data to profiler.csv with all latencies
        if (profiler_) {
            profiler_->log_profiler_data(
                res.audio_capture_time_ms,
                res.dsp_latency_ms,
                res.mfcc_latency_ms,
                res.infer_time_ms,
                e2e_latency
            );
        }

        // --- ALERT LOGIC ---
        if (enable_sliding_window_ && res.status == "Crying") {
            logger_->alert("[ALERT] Continuous crying detected! Please check your baby.");
			continue;
        }
		
		if (res.status == "Crying") {
			cry_timestamps.push_back(current_time);
		}

		while (!cry_timestamps.empty() && (current_time - cry_timestamps.front() > Config::Output::TIME_WINDOW_SEC)) {
			cry_timestamps.pop_front();
		}

		if (cry_timestamps.size() >= Config::Output::MIN_FRAMES_ALERT) {
			logger_->alert("[ALERT] Continuous crying detected! Please check your baby.");
			cry_timestamps.clear();
		}
    }
}

void OutputThread::start() { thread_ = std::thread(&OutputThread::run, this); }
void OutputThread::join() { if (thread_.joinable()) thread_.join(); }