#include "audio_capture.hpp"
#include <iostream>
#include <chrono>
#include <thread>
#include <iomanip>

int main() {
    std::atomic<bool> stop_event{false};

    std::cout << "==================================================\n";
    std::cout << "[TEST] KHOI DONG HE THONG THU AM & TIEN XU LY\n";
    std::cout << "==================================================\n";

    // Khởi tạo luồng thu âm
    AudioCaptureThread audio_thread(stop_event, 0); // -1 để dùng mic mặc định

    // Các biến dùng để đo khoảng cách giữa các lần kích hoạt AI
    auto last_trigger_time = std::chrono::high_resolution_clock::now();
    int trigger_count = 0;

    // Thiết lập Callback để hứng dữ liệu 1.0s (16000 mẫu)
    audio_thread.setAudioReadyCallback([&](const AudioData& data) {
        auto current_time = std::chrono::high_resolution_clock::now();
        
        // 1. Tính toán khoảng thời gian (Interval) giữa 2 lần nhận dữ liệu
        std::chrono::duration<double, std::milli> interval_ms = current_time - last_trigger_time;
        last_trigger_time = current_time;

        trigger_count++;

        // Bỏ qua lần đếm đầu tiên vì nó là thời gian khởi động hệ thống
        if (trigger_count > 1) {
            std::cout << std::fixed << std::setprecision(3);
            std::cout << "[AI Trigger #" << trigger_count << "] "
                      << "Kich thuoc: " << data.audio.size() << " mau | "
                      << "Thoi gian DSP xu ly: " << data.audio_time_ms << " ms | "
                      << "Nhip do Overlap (Interval): " << interval_ms.count() << " ms\n";
        }
    });

    // Bắt đầu chạy hệ thống
    audio_thread.start();

    // Chạy test trong vòng 10 giây
    std::cout << "-> He thong dang chay. Ghi am trong 10 giay...\n";
    std::this_thread::sleep_for(std::chrono::seconds(10));

    // Dừng hệ thống
    std::cout << "-> Phat tin hieu dung he thong...\n";
    stop_event.store(true, std::memory_order_relaxed);
    
    audio_thread.join();
    std::cout << "[TEST] HOAN THANH.\n";

    return 0;
}