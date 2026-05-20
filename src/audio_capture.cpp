#include "audio_capture.hpp"
#include "filters/chebyshev.hpp"
#include "preprocessing/audio_preprocessors.hpp" 
#include "config.hpp"
#include <iostream>
#include <chrono>
#include <deque>
#include <cstring>

double getCurrentTimeSec() {
    auto now = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double>(now.time_since_epoch()).count();
}

// ---------------------------------------------------------
// CONSTRUCTOR & DESTRUCTOR
// ---------------------------------------------------------

// Khởi tạo constructor với DI
AudioCaptureThread::AudioCaptureThread(std::atomic<bool>& stop_event, int device_id, std::shared_ptr<ILogger> logger, std::shared_ptr<IProfiler> profiler)
    : stop_event_(stop_event), device_id_(device_id), stream_(nullptr),
      lockfree_buffer_(200), on_audio_ready_(nullptr),
      logger_(std::move(logger)), profiler_(std::move(profiler)) 
{
    PaError err = Pa_Initialize();
    if (err != paNoError && logger_ && logger_->is_enabled()) {
        logger_->error("PortAudio error: " + std::string(Pa_GetErrorText(err)));
    }
}

AudioCaptureThread::~AudioCaptureThread() {
    if (stream_) {
        Pa_AbortStream(stream_);
        Pa_CloseStream(stream_);
    }
    Pa_Terminate();
}

void AudioCaptureThread::setAudioReadyCallback(AudioReadyCallback callback) {
    on_audio_ready_ = std::move(callback);
}

uint64_t AudioCaptureThread::get_and_reset_max_cb_latency() {
    return max_cb_latency_ns_.exchange(0, std::memory_order_relaxed);
}

// ---------------------------------------------------------
// AUDIO CALLBACK (Hard Real-time)
// ---------------------------------------------------------
int AudioCaptureThread::paCallback(const void* inputBuffer, 
                                   [[maybe_unused]] void* outputBuffer,
                                   unsigned long framesPerBuffer,
                                   [[maybe_unused]] const PaStreamCallbackTimeInfo* timeInfo,
                                   [[maybe_unused]] PaStreamCallbackFlags statusFlags,
                                   void* userData) {
    
    AudioCaptureThread* self = static_cast<AudioCaptureThread*>(userData);

    if (self->stop_event_.load(std::memory_order_relaxed)) return paComplete;

    const float* in = static_cast<const float*>(inputBuffer);
    if (in != nullptr) {
		AudioChunk chunk;
        chunk.size = framesPerBuffer;
#ifdef ENABLE_DEBUG_TOOLS
        // 1. Bắt đầu đo giờ
        auto start_cb = std::chrono::high_resolution_clock::now();
#endif
		// Copy toàn bộ dữ liệu từ Mic vào struct bằng lệnh cấp thấp
        std::memcpy(chunk.data, in, framesPerBuffer * sizeof(float));

		self->lockfree_buffer_.try_enqueue(chunk);
#ifdef ENABLE_DEBUG_TOOLS
        // 2. Kết thúc đo giờ
        auto end_cb = std::chrono::high_resolution_clock::now();
        uint64_t duration = std::chrono::duration_cast<std::chrono::nanoseconds>(end_cb - start_cb).count();
        
        // 3. Cập nhật Max Latency (Lock-free update)
        uint64_t current_max = self->max_cb_latency_ns_.load(std::memory_order_relaxed);
        while (duration > current_max) {
            // Compare and swap để an toàn tuyệt đối trên đa luồng mà không cần mutex
            if (self->max_cb_latency_ns_.compare_exchange_weak(current_max, duration, std::memory_order_relaxed)) {
                break;
            }
        }
#endif
    }

    return paContinue;
}

// ---------------------------------------------------------
// RUN THREAD (DSP & Data Packaging)
// ---------------------------------------------------------
void AudioCaptureThread::run() {
    logger_->info("Khoi dong PortAudio...");

    PaStreamParameters inputParameters;
    inputParameters.device = (device_id_ >= 0) ? device_id_ : Pa_GetDefaultInputDevice();
    
    // 1. Kiểm tra có thiết bị nào không
    if (inputParameters.device == paNoDevice) {
        logger_->error("Khong co thiet bi am thanh nao kha dung!");
        return;
    }

    // 2. Kiểm tra ID có hợp lệ không
    const PaDeviceInfo* deviceInfo = Pa_GetDeviceInfo(inputParameters.device);
    if (!deviceInfo) {
        logger_->error("Device ID [" + std::to_string(inputParameters.device) + "] khong ton tai!");
        return;
    }

    // 3. Kiểm tra xem thiết bị này có phải Microphone không
    if (deviceInfo->maxInputChannels == 0) {
        logger_->error("Thiet bi [" + std::string(deviceInfo->name) + "] KHONG PHAI LA MICROPHONE (0 Input Channels)!");
        return;
    }

    logger_->info("Ket noi vao Mic: " + std::string(deviceInfo->name));

    inputParameters.channelCount = 1; // Rất nhiều Mic chỉ hỗ trợ 1 kênh (Mono)
    inputParameters.sampleFormat = paFloat32;
    inputParameters.suggestedLatency = deviceInfo->defaultHighInputLatency;
    inputParameters.hostApiSpecificStreamInfo = nullptr;

    unsigned long framesPerBuffer = Config::HW_PROCESS_CHUNK; 
    
    // 4. Mở luồng thu âm
    PaError err = Pa_OpenStream(&stream_, &inputParameters, nullptr, 
                                Config::HW_SAMPLE_RATE, framesPerBuffer, 
                                paClipOff, paCallback, this);
    
    if (err != paNoError) {
        logger_->error("Pa_OpenStream THAT BAI: " + std::string(Pa_GetErrorText(err)));
        return; 
    }
    
    logger_->info("Pa_OpenStream Thanh cong. Dang Start...");
    Pa_StartStream(stream_);

    // ChebyshevDecimator decimator(Config::DOWNSAMPLE_FACTOR);
    
    std::vector<std::shared_ptr<AudioProcessor>> procs;
    procs.push_back(std::make_shared<BandPassFilterProcessor>());
    // procs.push_back(std::make_shared<ZCRGateProcessor>(0.05)); 
    procs.push_back(std::make_shared<AutoGainControlProcessor>());
    AudioPipelineProcessor dsp_pipeline(procs);

    // Ở 48kHz, nửa giây là 24.000 mẫu. Gom đủ rồi mới chạy hạ tần.
    std::vector<float> local_chunk(Config::HW_PROCESS_CHUNK, 0.0f);   

    logger_->info("Da vao vong lap xu ly DSP...");

	// ------------------------------------------------------------------
    // HELPER 1: Hàm Lambda chuyên trách việc hút dữ liệu từ Lock-free Queue
    // ------------------------------------------------------------------

    auto fetch_audio_chunk = [&]() -> bool {
		AudioChunk chunk;
		
		// Chờ lấy nguyên một gói dữ liệu ra khỏi queue
		if (lockfree_buffer_.wait_dequeue_timed(chunk, std::chrono::milliseconds(5000))) {
			
			// Bơm dữ liệu từ struct vào mảng xử lý cục bộ
			std::memcpy(local_chunk.data(), chunk.data, chunk.size * sizeof(float));
			return true; 
		}
		return false; // Timeout hoặc kết thúc luồng
    };

    // ------------------------------------------------------------------
    // HELPER 2: Hàm Lambda chuyên trách DSP và Quản lý Cửa sổ trượt
    // ------------------------------------------------------------------
    auto process_and_dispatch = [&]() {
        profiler_->start_task("Audio_DSP");
        double capture_time = getCurrentTimeSec();
        auto start_audio_process = std::chrono::high_resolution_clock::now();

        // 1. DSP Pipeline
        // std::vector<float> audio_chunk = (Config::DOWNSAMPLE_FACTOR > 1) 
        //                                 ? decimator.process(local_chunk) 
        //                                 : local_chunk;
        
        // --- BƯỚC MỚI: CHUẨN HÓA BIÊN ĐỘ (PEAK NORMALIZATION) ---
        float max_amplitude = 0.0f;
        for (float sample : local_chunk) {
            max_amplitude = std::max(max_amplitude, std::abs(sample));
        }

        // Chỉ khuếch đại nếu âm thanh có biên độ lớn hơn 2% (0.02)
        // (Tránh khuếch đại tiếng xì xèo của phòng tĩnh lặng)
        if (max_amplitude > 0.02f && max_amplitude < 0.95f) {
            float scale_factor = 1.0f / max_amplitude; 
            // Tùy chọn: Không khuếch đại quá gắt (tối đa x10 lần)
            if (scale_factor > 10.0f) scale_factor = 10.0f; 
            
            for (float& sample : local_chunk) {
                sample *= scale_factor;
            }
        }
        
        dsp_pipeline.process(local_chunk);

        auto end_audio_process = std::chrono::high_resolution_clock::now();
        double audio_time_ms = std::chrono::duration<double, std::milli>(end_audio_process - start_audio_process).count();
            
        // Đóng gói và Gửi đi
        AudioData data;
        data.audio = local_chunk;
        data.timestamp = capture_time;
        data.audio_time_ms = audio_time_ms;

        if (on_audio_ready_) {
            on_audio_ready_(data);
        }
        profiler_->end_task("Audio_DSP");
    };

    // ==================================================================
    // VÒNG LẶP CHÍNH (MAIN LOOP) - Đã được làm phẳng hoàn toàn
    // ==================================================================

    int heartbeat = 0;
    while (!stop_event_.load(std::memory_order_relaxed)) {
        if (!fetch_audio_chunk()) break; 
        if (++heartbeat % 15 == 0) logger_->info("DSP Thread van dang hut du lieu tu Mic...");
        process_and_dispatch();
    }
    if (stream_) Pa_AbortStream(stream_);
}

void AudioCaptureThread::start() {
    thread_ = std::thread(&AudioCaptureThread::run, this);
}

void AudioCaptureThread::join() {
    if (thread_.joinable()) {
        thread_.join();
    }
}
