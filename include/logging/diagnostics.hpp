#pragma once
#include <string>
#include <memory>
#include <iostream>

// --- OUTPUT STREAM INTERFACE FOR FLEXIBLE REDIRECTION ---
// Allows users to redirect log outputs to different streams (stdout, stderr, file, etc.)
class ILogOutput {
public:
    virtual ~ILogOutput() = default;
    virtual void write(const std::string& message) = 0;
};

// Standard console output implementations
class ConsoleOutput : public ILogOutput {
public:
    void write(const std::string& message) override {
        std::cout << message;
        std::cout.flush();
    }
};

class ErrorConsoleOutput : public ILogOutput {
public:
    void write(const std::string& message) override {
        std::cerr << message;
        std::cerr.flush();
    }
};

// --- LOGGER INTERFACE ---
class ILogger {
public:
    virtual ~ILogger() = default;
    virtual void info(const std::string& msg) = 0;
    virtual void warn(const std::string& msg) = 0;
    virtual void alert(const std::string& msg) = 0;
    virtual void error(const std::string& msg) = 0;
    
    // Flexible output redirection methods
    virtual void set_info_output(std::shared_ptr<ILogOutput> output) = 0;
    virtual void set_warn_output(std::shared_ptr<ILogOutput> output) = 0;
    virtual void set_alert_output(std::shared_ptr<ILogOutput> output) = 0;
    virtual void set_error_output(std::shared_ptr<ILogOutput> output) = 0;
};

// --- PROFILER INTERFACE ---
class IProfiler {
public:
    virtual ~IProfiler() = default;
    virtual void start_task(const std::string& task_name) = 0;
    virtual float end_task(const std::string& task_name) = 0;
    
    // Optional: Log complete profiler data (latencies + hardware metrics)
    virtual void log_profiler_data(float audio_latency_ms, float dsp_latency_ms, float mfcc_latency_ms,
                                   float ai_latency_ms, float e2e_latency_ms) = 0;
};