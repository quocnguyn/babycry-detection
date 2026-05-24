#include "logging/async_logger.hpp"
#include <utility>

// --- HELPER FUNCTIONS ---

inline static void write_to_file(std::ofstream& file, const std::string& message, int& write_count, int flush_interval) {
	if (not file.is_open()) return;
	file << message;
	if (++write_count < flush_interval) return;
	file.flush();
	write_count = 0;
}

// ------------------------

void AsyncLogger::process_logs() {
    while (is_running_.load(std::memory_order_relaxed) || log_queue_.size() > 0) {
        auto msg_opt = log_queue_.pop(100);
        if (not msg_opt.has_value()) continue;
		
		std::lock_guard<std::mutex> lock(output_mutex_);
		
		char formatted_buf[256];
		snprintf(formatted_buf, sizeof(formatted_buf), "[%s] %s\n", msg_opt->level, msg_opt->message);
		std::string formatted(formatted_buf);
		
		// Write to file with smart buffering
		write_to_file(log_file_, formatted, log_write_count_, LOG_FLUSH_INTERVAL);
		
		// Route to appropriate output stream based on level
		std::string level(msg_opt->level);
		if (level == "INFO" && info_output_) 	{ info_output_->write(formatted);  } else
		if (level == "WARN" && warn_output_) 	{ warn_output_->write(formatted);  } else
		if (level == "ALERT" && alert_output_) 	{ alert_output_->write(formatted); } else
		if (level == "ERROR" && error_output_) 	{ error_output_->write(formatted); } else {}
    }
}

AsyncLogger::AsyncLogger(const std::string& filepath) 
    : log_queue_(2000), is_running_(true) {  // Increased from 1000 for buffering spikes
    log_file_.open(filepath, std::ios::app);
    
    // Default outputs: console for INFO/WARN, stderr for ALERT/ERROR
    info_output_ = std::make_shared<ConsoleOutput>();
    warn_output_ = std::make_shared<ConsoleOutput>();
    alert_output_ = std::make_shared<ErrorConsoleOutput>();  // ALERT goes to stderr by default
    error_output_ = std::make_shared<ErrorConsoleOutput>();
    
    worker_thread_ = std::thread(&AsyncLogger::process_logs, this);
}

AsyncLogger::~AsyncLogger() {
    is_running_.store(false, std::memory_order_relaxed);
    if (worker_thread_.joinable()) worker_thread_.join();
    if (log_file_.is_open()) log_file_.close();
}

void AsyncLogger::push_log(const char* lvl, std::string_view msg) {
    LogMessage lm;
    std::strncpy(lm.level, lvl, sizeof(lm.level) - 1);
    lm.level[sizeof(lm.level) - 1] = '\0';
    std::strncpy(lm.message, msg.data(), sizeof(lm.message) - 1);
    lm.message[sizeof(lm.message) - 1] = '\0';
    log_queue_.push(lm);
}

void AsyncLogger::info(const std::string& msg) { push_log("INFO", msg); }
void AsyncLogger::warn(const std::string& msg) { push_log("WARN", msg); }
void AsyncLogger::alert(const std::string& msg) { push_log("ALERT", msg); }
void AsyncLogger::error(const std::string& msg) { push_log("ERROR", msg); }

void AsyncLogger::set_info_output(std::shared_ptr<ILogOutput> output) {
    std::lock_guard<std::mutex> lock(output_mutex_);
    info_output_ = std::move(output);
}

void AsyncLogger::set_warn_output(std::shared_ptr<ILogOutput> output) {
    std::lock_guard<std::mutex> lock(output_mutex_);
    warn_output_ = std::move(output);
}

void AsyncLogger::set_alert_output(std::shared_ptr<ILogOutput> output) {
    std::lock_guard<std::mutex> lock(output_mutex_);
    alert_output_ = std::move(output);
}

void AsyncLogger::set_error_output(std::shared_ptr<ILogOutput> output) {
    std::lock_guard<std::mutex> lock(output_mutex_);
    error_output_ = std::move(output);
}
