#pragma once
#include "moodycamel/readerwritercircularbuffer.h" // Thư viện Lock-free
#include "logging/diagnostics.hpp"
#include "config.hpp"
#include <thread>
#include <atomic>
#include <vector>
#include <functional> // Cần thiết cho std::function
#include <chrono>
#include <portaudio.h>

struct AudioData {
    const float* audio;
	size_t audio_size;
    float timestamp;
    float audio_time_ms;
};

struct AudioChunk {
    float data[Config::Audio::HW_PROCESS_CHUNK]; 
    unsigned long size;
    std::chrono::time_point<std::chrono::steady_clock> capture_time;  // Timestamp when audio was captured by callback
};

// Định nghĩa kiểu Callback: Nhận 1 gói AudioData (1s), không trả về gì
using AudioReadyCallback = std::function<void(const AudioData&)>;

class AudioCaptureThread {
private:
    std::atomic<bool>& stop_event_;
    int device_id_;
    std::thread thread_;
    PaStream* stream_;

    moodycamel::BlockingReaderWriterCircularBuffer<AudioChunk> lockfree_buffer_;
    
    // Con trỏ hàm Callback thay thế cho ThreadSafeQueue
    AudioReadyCallback on_audio_ready_;
    
    std::shared_ptr<ILogger> logger_;
    std::shared_ptr<IProfiler> profiler_;

    std::atomic<uint64_t> max_cb_latency_ns_{0};
    std::atomic<float> last_audio_capture_latency_{0.0f};  // Last measured audio capture latency in ms

    static int paCallback(const void* inputBuffer, void* outputBuffer,
                          unsigned long framesPerBuffer,
                          const PaStreamCallbackTimeInfo* timeInfo,
                          PaStreamCallbackFlags statusFlags,
                          void* userData);

    void run();

public:
    // Constructor không còn phụ thuộc vào bất kỳ Queue nào
    AudioCaptureThread(std::atomic<bool>& stop_event, int device_id,
                       std::shared_ptr<ILogger> logger, std::shared_ptr<IProfiler> profiler);
    ~AudioCaptureThread();
    
    // Hàm cung cấp đầu ra dữ liệu
    void setAudioReadyCallback(AudioReadyCallback callback);
    uint64_t get_and_reset_max_cb_latency();
    float get_last_audio_capture_latency() const { return last_audio_capture_latency_.load(std::memory_order_relaxed); }

    void start();
    void join();
};