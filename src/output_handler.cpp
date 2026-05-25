#include "output_handler.hpp"
#include "config.hpp"
#include "logging/log_utils.hpp"
#include <iostream>
#include <fstream>
#include <iomanip>
#include <chrono>
#include <cstdio>

// --- HELPER FUNCTIONS ---

inline static float getPerfCounterSec() {
    auto now = std::chrono::high_resolution_clock::now();
    auto duration = now.time_since_epoch();
    return std::chrono::duration<float>(duration).count();
}

// ------------------------

// Cập nhật Constructor nhận thêm cờ enable_filtering và enable_alerts
OutputThread::OutputThread(
    ThreadSafeQueue<OutputData>& output_queue, std::atomic<bool>& stop_event,
    const OutputConfig& config, std::shared_ptr<ILogger> logger, std::shared_ptr<IProfiler> profiler
) : output_queue_(output_queue), stop_event_(stop_event),
    log_file_(config.log_file), logger_(logger), profiler_(profiler),
    enable_filtering_(config.enable_filtering), enable_sliding_window_(config.enable_sliding_window)
{
    
    std::ofstream file(log_file_, std::ios::out);
    if (file.is_open()) {
        // Thêm cột Smoothed_Prob để dễ debug trong file CSV
        file << "Timestamp,Status,Raw_Prob,Smoothed_Prob\n";
        file.close();
    } else {
        char errbuf[256];
        snprintf(errbuf, sizeof(errbuf), "Could not create log file: %s", log_file_.c_str());
        logger_->error(errbuf);
    }
}

void OutputThread::run() {
    logger_->info("Starting output module...");

    char infobuf[512];
    snprintf(infobuf, sizeof(infobuf), "         - Sliding Window Logic (%u frames / %u s): %s",
             Config::Output::MIN_FRAMES_ALERT, Config::Output::TIME_WINDOW_SEC,
             enable_sliding_window_ ? "ON" : "OFF");
    logger_->info(infobuf);
    
    snprintf(infobuf, sizeof(infobuf), "         - Advanced Filtering (EMA+Hysteresis): %s",
             enable_filtering_ ? "ON" : "OFF");
    logger_->info(infobuf);

    std::ofstream file(log_file_, std::ios::app);

    while (not stop_event_.load()) {
        auto opt_res = output_queue_.pop(1000); 
        if (not opt_res.has_value()) continue;

        OutputData res = opt_res.value();
        float current_time = getPerfCounterSec();

        // =================================================================
        // LOGIC QUYẾT ĐỊNH TRẠNG THÁI KHÓC/NÍN (DECOUPLED)
        // =================================================================

		smoothed_prob = enable_filtering_
						? (Config::Output::ALPHA_SMOOTH * (res.prob - smoothed_prob) + smoothed_prob)
						: res.prob;

		is_crying_state = (smoothed_prob >= Config::Output::THRESHOLD_TRIGGER) || 
                  (enable_filtering_ && is_crying_state && smoothed_prob > Config::Output::THRESHOLD_RELEASE);

		res.status = is_crying_state ? "Crying" : "Normal";
        
        // =================================================================

        // Calculate E2E latency using steady_clock for precision
        // This avoids the clock source mismatch (system_clock epoch) and precision loss (float)
        auto now = std::chrono::steady_clock::now();
        float e2e_latency = std::chrono::duration<float, std::milli>(now - res.capture_timestamp).count();

		char logbuf[256];
        snprintf(logbuf, sizeof(logbuf), "%s,%s,%.6f,%.6f\n",
                 logging::utils::get_formatted_timestamp().c_str(),
				 res.status.c_str(),
				 res.prob,
				 smoothed_prob);
		
        logging::utils::write_to_file(file, logbuf, write_count_, FLUSH_INTERVAL);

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
        if (not enable_sliding_window_ && res.status == "Crying") {
            logger_->alert("Continuous crying detected! Please check your baby.");
			continue;
        }
		
		if (res.status == "Crying") {
			cry_timestamps.push_back(current_time);
		}

		while (not cry_timestamps.empty() && (current_time - cry_timestamps.front() > Config::Output::TIME_WINDOW_SEC)) {
			cry_timestamps.pop_front();
		}

		if (cry_timestamps.size() >= Config::Output::MIN_FRAMES_ALERT) {
			logger_->alert("Continuous crying detected! Please check your baby.");
			cry_timestamps.clear();
		}
    }
}

void OutputThread::start() { thread_ = std::thread(&OutputThread::run, this); }
void OutputThread::join() { if (thread_.joinable()) thread_.join(); }