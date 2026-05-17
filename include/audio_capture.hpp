#pragma once
#include "moodycamel/readerwritercircularbuffer.h" // Thư viện Lock-free
#include <thread>
#include <atomic>
#include <vector>
#include <functional> // Cần thiết cho std::function
#include <portaudio.h>

struct AudioData {
    std::vector<float> audio;
    double timestamp;
    double audio_time_ms;
};

// Định nghĩa kiểu Callback: Nhận 1 gói AudioData (1s), không trả về gì
using AudioReadyCallback = std::function<void(const AudioData&)>;

class AudioCaptureThread {
private:
    std::atomic<bool>& stop_event_;
    int device_id_;
    std::thread thread_;
    PaStream* stream_;

    moodycamel::BlockingReaderWriterCircularBuffer<float> lockfree_buffer_;
    
    // Con trỏ hàm Callback thay thế cho ThreadSafeQueue
    AudioReadyCallback on_audio_ready_; 

    static int paCallback(const void* inputBuffer, void* outputBuffer,
                          unsigned long framesPerBuffer,
                          const PaStreamCallbackTimeInfo* timeInfo,
                          PaStreamCallbackFlags statusFlags,
                          void* userData);

    void run();

public:
    // Constructor không còn phụ thuộc vào bất kỳ Queue nào
    AudioCaptureThread(std::atomic<bool>& stop_event, int device_id = 0);
    ~AudioCaptureThread();
    
    // Hàm cung cấp đầu ra dữ liệu
    void setAudioReadyCallback(AudioReadyCallback callback);

    void start();
    void join();
};