#pragma once
#include <vector>
#include <memory>
#include <functional>
#include <chrono>
#include "audio_capture.hpp"
#include "preprocessing/mfcc.hpp"
#include "logging/diagnostics.hpp"
#include "config.hpp"

// Chuyển struct này từ main.cpp sang đây
struct PipelineTrace {
    std::vector<float> features;        
    std::chrono::time_point<std::chrono::steady_clock> capture_timestamp;  // Steady clock timestamp
    float dsp_latency_ms;              
    float mfcc_latency_ms;             
};

class AudioStreamAdapter {
public:
    using TraceCallback = std::function<void(PipelineTrace&&)>;

    AudioStreamAdapter(std::shared_ptr<ILogger> logger, std::shared_ptr<IProfiler> profiler);

    // Nơi đăng ký hàm xử lý khi có dữ liệu Tensor AI sẵn sàng
    void setTraceCallback(TraceCallback callback);

    // Hàm nhận dữ liệu âm thanh từ Microphone (để nhúng vào callback của AudioCapture)
    void process(const AudioData& data);

private:
    std::shared_ptr<ILogger> logger_;
    std::shared_ptr<IProfiler> profiler_;
    TraceCallback on_trace_ready_;

    // Các thành phần xử lý
    MFCCPreprocessor::InitParameters mfcc_params_;
    MFCCPreprocessor mfcc_extractor_;
    FeatureWindow feature_window_;

    // Quản lý bộ đệm trượt (Sliding Buffer)
    std::vector<float> sliding_buffer_;
    size_t adapter_read_pos_ = 0;
    size_t adapter_write_pos_ = 0;
    
    // Trạng thái cửa sổ nhảy (Inference Hop)
    uint32_t frames_since_last_inference_ = 0;
    bool is_first_inference_ = true;

    // Hàm con xử lý từng nhịp (Khử Arrow Anti-pattern)
    void process_single_hop(const float* chunk_ptr, const AudioData& data, size_t local_process_idx);
};