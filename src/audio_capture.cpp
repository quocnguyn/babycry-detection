#include "audio_capture.hpp"
#include "filters/chebyshev.hpp"
#include "preprocessing/audio_preprocessors.hpp" 
#include "config.hpp"
#include <iostream>
#include <chrono>
#include <deque>
#include <cstring>
#include <cstdio>

float getCurrentTimeSec() {
    auto now = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<float>(now.time_since_epoch()).count();
}

// ---------------------------------------------------------
// CONSTRUCTOR & DESTRUCTOR
// ---------------------------------------------------------

// Khởi tạo constructor với DI
AudioCaptureThread::AudioCaptureThread(std::atomic<bool>& stop_event, int device_id, std::shared_ptr<ILogger> logger, std::shared_ptr<IProfiler> profiler)
    : stop_event_(stop_event), device_id_(device_id), stream_(nullptr),
      lockfree_buffer_(Config::Audio::LOCKFREE_BUFFER_SIZE), on_audio_ready_(nullptr),
      logger_(std::move(logger)), profiler_(std::move(profiler)) 
{
    PaError err = Pa_Initialize();
    if (err != paNoError && logger_) {
        char errbuf[256];
        snprintf(errbuf, sizeof(errbuf), "PortAudio error: %s", Pa_GetErrorText(err));
        logger_->error(errbuf);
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
        // Capture timestamp at the exact moment audio is received
        auto capture_time = std::chrono::steady_clock::now();
        
		AudioChunk chunk;
        chunk.size = framesPerBuffer;
        chunk.capture_time = capture_time;  // Store steady_clock timestamp
        
        // 1. Bắt đầu đo giờ
        auto start_cb = std::chrono::high_resolution_clock::now();
		// Copy toàn bộ dữ liệu từ Mic vào struct bằng lệnh cấp thấp
        std::memcpy(chunk.data, in, framesPerBuffer * sizeof(float));

		self->lockfree_buffer_.try_enqueue(chunk);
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
        char errbuf[256];
        snprintf(errbuf, sizeof(errbuf), "Device ID [%d] khong ton tai!", inputParameters.device);
        logger_->error(errbuf);
        return;
    }

    // 3. Kiểm tra xem thiết bị này có phải Microphone không
    if (deviceInfo->maxInputChannels == 0) {
        char errbuf[256];
        snprintf(errbuf, sizeof(errbuf), "Thiet bi [%s] KHONG PHAI LA MICROPHONE (0 Input Channels)!",
                 deviceInfo->name);
        logger_->error(errbuf);
        return;
    }

    logger_->info(std::string("Ket noi vao Mic: ") + deviceInfo->name);

    inputParameters.channelCount = 1; // Rất nhiều Mic chỉ hỗ trợ 1 kênh (Mono)
    inputParameters.sampleFormat = paFloat32;
    inputParameters.suggestedLatency = deviceInfo->defaultHighInputLatency;
    inputParameters.hostApiSpecificStreamInfo = nullptr;

    unsigned long framesPerBuffer = Config::Audio::HW_PROCESS_CHUNK; 
    
    // 4. Mở luồng thu âm
    PaError err = Pa_OpenStream(&stream_, &inputParameters, nullptr, 
                                Config::Audio::HW_SAMPLE_RATE, framesPerBuffer, 
                                paClipOff, paCallback, this);
    
    if (err != paNoError) {
        char errbuf[256];
        snprintf(errbuf, sizeof(errbuf), "Pa_OpenStream THAT BAI: %s", Pa_GetErrorText(err));
        logger_->error(errbuf);
        return; 
    }
    
    logger_->info("Pa_OpenStream Thanh cong. Dang Start...");
    Pa_StartStream(stream_);

    // ChebyshevDecimator decimator(Config::DOWNSAMPLE_FACTOR);
    
    std::vector<std::shared_ptr<AudioProcessor>> procs;
    procs.push_back(std::make_shared<BandPassFilterProcessor>());
    procs.push_back(std::make_shared<ZCRGateProcessor>(Config::NoiseReduction::ZCR_MIN_THRESHOLD)); 
    procs.push_back(std::make_shared<AutoGainControlProcessor>());
    AudioPipelineProcessor dsp_pipeline(procs);

    // Ở 16kHz, nửa giây là 8.000 mẫu.
    std::vector<float> local_chunk(Config::Audio::HW_PROCESS_CHUNK, 0.0f);   

    logger_->info("Da vao vong lap xu ly DSP...");

	// ------------------------------------------------------------------
    // HELPER 1: Hàm Lambda chuyên trách việc hút dữ liệu từ Lock-free Queue
    // ------------------------------------------------------------------

    auto fetch_audio_chunk = [&]() -> bool {
		AudioChunk chunk;
		
		// Chờ lấy nguyên một gói dữ liệu ra khỏi queue
		if (lockfree_buffer_.wait_dequeue_timed(chunk, std::chrono::milliseconds(Config::Audio::FETCH_TIMEOUT_MS))) {
			
			// Bơm dữ liệu từ struct vào mảng xử lý cục bộ
			std::memcpy(local_chunk.data(), chunk.data, chunk.size * sizeof(float));
			
			// Measure actual audio capture latency (from callback to dequeue)
			auto current_time = std::chrono::steady_clock::now();
			float audio_capture_latency_ms = std::chrono::duration<float, std::milli>(current_time - chunk.capture_time).count();
			last_audio_capture_latency_ = audio_capture_latency_ms;
			
			return true; 
		}
		return false; // Timeout hoặc kết thúc luồng
    };

    // ------------------------------------------------------------------
    // HELPER 2: Hàm Lambda chuyên trách DSP và Quản lý Cửa sổ trượt
    // ------------------------------------------------------------------
    auto process_and_dispatch = [&]() {
        profiler_->start_task("Audio_DSP");
        float capture_time = getCurrentTimeSec();
        auto start_audio_process = std::chrono::high_resolution_clock::now();

        // 1. DSP Pipeline
        // std::vector<float> audio_chunk = (Config::DOWNSAMPLE_FACTOR > 1) 
        //                                 ? decimator.process(local_chunk) 
        //                                 : local_chunk;
        
        dsp_pipeline.process(local_chunk);

        auto end_audio_process = std::chrono::high_resolution_clock::now();
        float audio_time_ms = std::chrono::duration<float, std::milli>(end_audio_process - start_audio_process).count();
            
        // Đóng gói và Gửi đi
        AudioData data;
        data.audio = local_chunk.data();
		data.audio_size = local_chunk.size();
        data.timestamp = capture_time;
        data.audio_time_ms = audio_time_ms;

        if (on_audio_ready_) { on_audio_ready_(data); }
        profiler_->end_task("Audio_DSP");
    };

    // ==================================================================
    // VÒNG LẶP CHÍNH (MAIN LOOP) - Đã được làm phẳng hoàn toàn
    // ==================================================================

    int heartbeat = 0;
    while (not stop_event_.load(std::memory_order_relaxed)) {
		if (not fetch_audio_chunk()) break; 

        process_and_dispatch();

        if (++heartbeat % Config::System::LOG_HEARTBEAT_INTERVAL != 0) continue;
		logger_->info("DSP Thread van dang hut du lieu tu Mic...");
    }
    if (stream_) Pa_AbortStream(stream_);
}

void AudioCaptureThread::start() { thread_ = std::thread(&AudioCaptureThread::run, this); }
void AudioCaptureThread::join() { if (thread_.joinable()) thread_.join(); }
