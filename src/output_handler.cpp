#include "output_handler.hpp"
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

double getPerfCounterSec() {
    auto now = std::chrono::high_resolution_clock::now();
    auto duration = now.time_since_epoch();
    return std::chrono::duration<double>(duration).count();
}

// Cập nhật Constructor nhận thêm cờ enable_filtering và enable_alerts
OutputThread::OutputThread(
    ThreadSafeQueue<OutputData>& output_queue, std::atomic<bool>& stop_event,
    std::string log_file, bool enable_filtering, bool enable_alerts, std::shared_ptr<ILogger> logger)
    : output_queue_(output_queue), stop_event_(stop_event), log_file_(log_file), enable_filtering_(enable_filtering), enable_alerts_(enable_alerts), logger_(logger) {
    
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

    logger_->info("         - Alert Logic (" + std::to_string(MIN_FRAMES_ALERT) + " frames / " + std::to_string(TIME_WINDOW_SEC) + "s): " + std::string(enable_alerts_ ? "ON" : "OFF") + "\n");
    logger_->info("         - Advanced Filtering (EMA+Hysteresis): " + std::string(enable_filtering_ ? "ON" : "OFF") + "\n");

    std::ofstream file(log_file_, std::ios::app);

    while (!stop_event_.load()) {
        auto opt_res = output_queue_.pop(1000); 
        if (!opt_res) continue;

        OutputData res = opt_res.value();
        double current_time = getPerfCounterSec();

        // =================================================================
        // LOGIC QUYẾT ĐỊNH TRẠNG THÁI KHÓC/NÍN (DECOUPLED)
        // =================================================================
        if (enable_filtering_) {
            // 1. Chạy qua bộ lọc nếu được kích hoạt
            smoothed_prob = (ALPHA_SMOOTH * res.prob) + ((1.0 - ALPHA_SMOOTH) * smoothed_prob);

            if (!is_crying_state && smoothed_prob >= THRESHOLD_TRIGGER) {
                is_crying_state = true;  
            } 
            else if (is_crying_state && smoothed_prob <= THRESHOLD_RELEASE) {
                is_crying_state = false; 
            }
            res.status = is_crying_state ? "Crying" : "Normal";
        } 
        else {
            // 2. Chạy thô (Raw Mode) - Quyết định ngay bằng ngưỡng 0.5 cơ bản
            smoothed_prob = res.prob; // Ghi log bằng raw prob luôn
            res.status = (res.prob >= 0.50) ? "Crying" : "Normal";
        }
        
        // =================================================================

        double e2e_latency = 0.0;
        if (res.capture_time > 0) {
            e2e_latency = (current_time - res.capture_time) * 1000.0;
        }

        if (file.is_open()) {
            file << std::fixed << std::setprecision(4)
                 << getFormattedTimestamp() << ","
                 << res.status << ","
                 << res.prob << ","           // Xác suất thô từ mô hình AI
                 << smoothed_prob << ","      // Xác suất sau khi đi qua EMA
                 << res.diagnosis << ","
                 << std::setprecision(2)
                 << res.audio_time_ms << ","
                 << res.mfcc_time_ms << ","
                 << res.infer_time_ms << ","
                 << e2e_latency << "\n";
            file.flush();
        }

        // --- ALERT LOGIC ---
        if (!enable_alerts_ && res.status == "Crying") {
            logger_->warn("[ALERT] Continuous crying detected! Please check your baby.");
        }
        else {
            if (res.status == "Crying") {
                cry_timestamps.push_back(current_time);
            }

            while (!cry_timestamps.empty() && (current_time - cry_timestamps.front() > TIME_WINDOW_SEC)) {
                cry_timestamps.pop_front();
            }

            if (cry_timestamps.size() >= MIN_FRAMES_ALERT) {
                logger_->warn("[ALERT] Continuous crying detected! Please check your baby.");
                cry_timestamps.clear();
            }
        }
    }
}

void OutputThread::start() { thread_ = std::thread(&OutputThread::run, this); }
void OutputThread::join() { if (thread_.joinable()) thread_.join(); }