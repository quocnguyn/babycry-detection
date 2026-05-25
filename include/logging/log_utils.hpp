#pragma once
#include <chrono>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <string_view>

namespace logging::utils {

inline std::tm safe_localtime(std::time_t t) {
    std::tm bt{};
    localtime_r(&t, &bt);
    return bt;
}

inline std::string get_formatted_timestamp() {
    auto now = std::chrono::system_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
    std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm bt = safe_localtime(t);

    std::ostringstream oss;
    oss << std::put_time(&bt, "%H:%M:%S") << '.' << std::setfill('0') << std::setw(3) << ms.count();
    return oss.str();
}

inline void write_to_file(std::ofstream& file, std::string_view message, int& write_count, int flush_interval) {
    if (not file.is_open()) return;
    file << message;
    if (++write_count < flush_interval) return;
    file.flush();
    write_count = 0;
}

}  // namespace logging::utils
