#include "preprocessing/audio_stream_adapter.hpp"
#include <cstring>

AudioStreamAdapter::AudioStreamAdapter(std::shared_ptr<ILogger> logger, std::shared_ptr<IProfiler> profiler)
    : logger_(std::move(logger)), profiler_(std::move(profiler)),
      mfcc_params_{Config::MFCC::SAMPLE_RATE, Config::MFCC::N_FFT, Config::MFCC::TARGET_HOP, 
                   Config::MFCC::N_MELS, Config::MFCC::N_MFCC, Config::MFCC::TARGET_WIDTH},
      mfcc_extractor_(mfcc_params_, logger_),
      feature_window_(Config::MFCC::N_MFCC, Config::MFCC::TARGET_WIDTH),
      sliding_buffer_(Config::Audio::SLIDING_BUFFER_CAPACITY, 0.0f) 
{
}

void AudioStreamAdapter::setTraceCallback(TraceCallback callback) {
    on_trace_ready_ = std::move(callback);
}

void AudioStreamAdapter::process_single_hop(const float* chunk_ptr, const AudioData& data, size_t local_process_idx) {
    profiler_->start_task("MFCC_Extract");
    const std::vector<float>* frame_mfcc = mfcc_extractor_.extract_features(chunk_ptr, Config::MFCC::TARGET_HOP);
    double current_mfcc_latency = profiler_->end_task("MFCC_Extract");

    // [GUARD 1] Chưa đủ mẫu khởi động MFCC
    if (!frame_mfcc) return; 

    feature_window_.push_frame(*frame_mfcc);
    
    // [GUARD 2] Chưa gom đủ frames cho AI Tensor
    if (!feature_window_.is_ready()) return; 

    frames_since_last_inference_++;
    
    // [GUARD 3] Đợi cửa sổ trượt đủ khoảng cách
    if (!is_first_inference_ && frames_since_last_inference_ < Config::AI::INFERENCE_HOP_FRAMES) return; 

    const float* tensor_ptr = feature_window_.get_normalized_tensor();
    
    // [GUARD 4] Xảy ra lỗi lấy Tensor
    if (!tensor_ptr) return; 

    // --- VƯỢT QUA MỌI GUARD, ĐÓNG GÓI VÀ GỬI ĐI ---
    PipelineTrace trace;
    trace.features.assign(tensor_ptr, tensor_ptr + Config::AI::TENSOR_SIZE);
    
    // Capture timestamp using steady_clock for accurate E2E latency measurement
    trace.capture_timestamp = std::chrono::steady_clock::now();
    
    // DSP latency from actual processing time
    trace.dsp_latency_ms = data.audio_time_ms / (data.audio_size / static_cast<float>(Config::MFCC::TARGET_HOP));
    trace.mfcc_latency_ms = current_mfcc_latency;
    
    if (on_trace_ready_) {
        on_trace_ready_(std::move(trace));
    }
    
    frames_since_last_inference_ = 0;
    is_first_inference_ = false;
}

void AudioStreamAdapter::process(const AudioData& data) {
    if (data.audio == nullptr || data.audio_size == 0) return;
    size_t new_data_size = data.audio_size;

    // 1. Quản lý Sliding Buffer
    if (adapter_write_pos_ + new_data_size > sliding_buffer_.size()) {
        size_t residual = adapter_write_pos_ - adapter_read_pos_;
        if (residual > 0) {
            std::memmove(sliding_buffer_.data(), sliding_buffer_.data() + adapter_read_pos_, residual * sizeof(float));
        }
        adapter_read_pos_ = 0;
        adapter_write_pos_ = residual;
        
        if (adapter_write_pos_ + new_data_size > sliding_buffer_.size()) {
            sliding_buffer_.resize(adapter_write_pos_ + new_data_size + Config::MFCC::TARGET_HOP);
        }
    }

    std::memcpy(sliding_buffer_.data() + adapter_write_pos_, data.audio, new_data_size * sizeof(float));
    adapter_write_pos_ += new_data_size;
    
    size_t local_process_idx = 0; 

    // 2. Trượt qua các nhịp
    while (adapter_write_pos_ - adapter_read_pos_ >= Config::MFCC::TARGET_HOP) {
        process_single_hop(sliding_buffer_.data() + adapter_read_pos_, data, local_process_idx);
        
        adapter_read_pos_ += Config::MFCC::TARGET_HOP;    
        local_process_idx += Config::MFCC::TARGET_HOP;   
    }
}