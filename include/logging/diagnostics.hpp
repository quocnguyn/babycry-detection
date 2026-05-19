#pragma once
#include <string>

// --- INTERFACES ---
class ILogger {
public:
    virtual ~ILogger() = default;
    virtual void info(const std::string& msg) = 0;
    virtual void warn(const std::string& msg) = 0;
    virtual void error(const std::string& msg) = 0;
    virtual bool is_enabled() const = 0;
};

class IProfiler {
public:
    virtual ~IProfiler() = default;
    virtual void start_task(const std::string& task_name) = 0;
    virtual double end_task(const std::string& task_name) = 0;
};

// --- NULL IMPLEMENTATIONS (PRODUCTION ZERO-OVERHEAD) ---
class NullLogger : public ILogger {
public:
    void info(const std::string&) override {}
    void warn(const std::string&) override {}
    void error(const std::string&) override {}
    bool is_enabled() const override { return false; }
};

class NullProfiler : public IProfiler {
public:
    void start_task(const std::string&) override {}
    double end_task(const std::string&) override { return 0.0; }
};