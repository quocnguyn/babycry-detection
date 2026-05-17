#include "audio_capture.hpp"
#include "filters/chebyshev.hpp"
#include "preprocessing/audio_preprocessors.hpp" 
#include "config.hpp"
#include <iostream>
#include <chrono>
#include <deque>

double getCurrentTimeSec() {
    auto now = std::chrono::high_resolution_clock::now();
    auto duration = now.time_since_epoch();
    return std::chrono::duration<double>(duration).count();
}

// ---------------------------------------------------------
// CONSTRUCTOR & DESTRUCTOR
// ---------------------------------------------------------
AudioCaptureThread::AudioCaptureThread(std::atomic<bool>& stop_event, int device_id)
    : stop_event_(stop_event), 
      device_id_(device_id), 
      stream_(nullptr),
      lockfree_buffer_(96000), // An toàn cho 2 giây âm thanh ở 48kHz
      on_audio_ready_(nullptr) // Mặc định chưa có ai nhận dữ liệu
{
    PaError err = Pa_Initialize();
    if (err != paNoError) {
        std::cerr << "[AUDIO] PortAudio error: " << Pa_GetErrorText(err) << std::endl;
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

    if (self->stop_event_.load(std::memory_order_relaxed)) {
        return paComplete;
    }

    const float* in = static_cast<const float*>(inputBuffer);
    if (in != nullptr) {
        auto start_cb = std::chrono::high_resolution_clock::now();
        
        for (unsigned long i = 0; i < framesPerBuffer; ++i) {
            if (!self->lockfree_buffer_.try_enqueue(in[i])) {
                break; // Vứt bỏ nếu Buffer đầy
            }
        }
        // --- KẾT THÚC ĐO GIỜ ---
        auto end_cb = std::chrono::high_resolution_clock::now();
        
        // CẢNH BÁO: CHỈ DÙNG ĐỂ TEST!
        // Trong môi trường Production, KHÔNG BAO GIỜ dùng std::cout trong callback.
        // Nó sẽ phá vỡ tính Real-time. Xóa đoạn in này sau khi test xong.
        auto cb_duration = std::chrono::duration_cast<std::chrono::nanoseconds>(end_cb - start_cb).count();
        if (framesPerBuffer > 0) { // Tránh in quá nhiều, có thể dùng biến đếm tĩnh để in mỗi 50 lần
            static int cb_count = 0;
            if (++cb_count % 50 == 0) {
                    std::cout << "   -> [Hardware CB] Push " << framesPerBuffer 
                            << " mau vao Lock-free queue ton: " << cb_duration << " ns\n";
            }
        }
    }

    return paContinue;
}

// ---------------------------------------------------------
// RUN THREAD (DSP & Data Packaging)
// ---------------------------------------------------------
void AudioCaptureThread::run() {
    std::cout << "[AUDIO_THREAD] Dang khoi dong PortAudio...\n";

    PaStreamParameters inputParameters;
    inputParameters.device = (device_id_ >= 0) ? device_id_ : Pa_GetDefaultInputDevice();
    
    // 1. Kiểm tra có thiết bị nào không
    if (inputParameters.device == paNoDevice) {
        std::cerr << "\033[1;31m[AUDIO FATAL] Khong co thiet bi am thanh nao kha dung!\033[0m\n";
        return;
    }

    // 2. Kiểm tra ID có hợp lệ không
    const PaDeviceInfo* deviceInfo = Pa_GetDeviceInfo(inputParameters.device);
    if (!deviceInfo) {
        std::cerr << "\033[1;31m[AUDIO FATAL] Device ID [" << inputParameters.device << "] khong ton tai!\033[0m\n";
        return;
    }

    // 3. Kiểm tra xem thiết bị này có phải Microphone không
    if (deviceInfo->maxInputChannels == 0) {
        std::cerr << "\033[1;31m[AUDIO FATAL] Thiet bi [" << deviceInfo->name 
                  << "] KHONG PHAI LA MICROPHONE (0 Input Channels)!\033[0m\n";
        return;
    }

    std::cout << "[AUDIO_THREAD] Ket noi vao Mic: " << deviceInfo->name << "\n";

    inputParameters.channelCount = 1; // Rất nhiều Mic chỉ hỗ trợ 1 kênh (Mono)
    inputParameters.sampleFormat = paFloat32;
    inputParameters.suggestedLatency = deviceInfo->defaultLowInputLatency;
    inputParameters.hostApiSpecificStreamInfo = nullptr;

    unsigned long framesPerBuffer = Config::HW_PROCESS_CHUNK; 
    
    // 4. Mở luồng thu âm
    PaError err = Pa_OpenStream(&stream_, &inputParameters, nullptr, 
                                Config::HW_SAMPLE_RATE, framesPerBuffer, 
                                paClipOff, paCallback, this);
    
    if (err != paNoError) {
        std::cerr << "\033[1;31m[AUDIO FATAL] Pa_OpenStream THAT BAI: " 
                  << Pa_GetErrorText(err) << "\033[0m\n";
        return; 
    }
    
    std::cout << "[AUDIO_THREAD] Pa_OpenStream Thanh cong. Dang Start...\n";
    Pa_StartStream(stream_);

    ChebyshevDecimator decimator(Config::DOWNSAMPLE_FACTOR);
    
    std::vector<std::shared_ptr<AudioProcessor>> procs;
    procs.push_back(std::make_shared<BandPassFilterProcessor>());
    procs.push_back(std::make_shared<ZCRGateProcessor>(0.05)); 
    procs.push_back(std::make_shared<AutoGainControlProcessor>());
    AudioPipelineProcessor dsp_pipeline(procs);

    // Ở 48kHz, nửa giây là 24.000 mẫu. Gom đủ rồi mới chạy hạ tần.
    std::vector<float> local_chunk(Config::HW_PROCESS_CHUNK, 0.0f);

    const size_t INFERENCE_WINDOW = Config::SAMPLE_RATE; 
    const size_t HOP_SIZE = Config::SAMPLE_RATE * 0.5; // 50% overlap     

    std::cout << "[AUDIO] Da vao vong lap xu ly DSP...\n";

// ------------------------------------------------------------------
    // HELPER 1: Hàm Lambda chuyên trách việc hút dữ liệu từ Lock-free Queue
    // ------------------------------------------------------------------
    auto fetch_audio_chunk = [&]() -> bool {
        size_t acquired = 0;
        while (acquired < Config::HW_PROCESS_CHUNK && !stop_event_.load(std::memory_order_relaxed)) {
            float sample;
            // Chờ tối đa 5ms để nhặt từng mẫu. Đánh thức tức thời khi có data.
            if (lockfree_buffer_.wait_dequeue_timed(sample, 5000)) {
                local_chunk[acquired++] = sample;
            }
        }
        return acquired == Config::HW_PROCESS_CHUNK;
    };

    // ------------------------------------------------------------------
    // HELPER 2: Hàm Lambda chuyên trách DSP và Quản lý Cửa sổ trượt
    // ------------------------------------------------------------------
    auto process_and_dispatch = [&]() {
        double capture_time = getCurrentTimeSec();
        auto start_audio_process = std::chrono::high_resolution_clock::now();

        // 1. DSP Pipeline
        std::vector<float> audio_chunk = (Config::DOWNSAMPLE_FACTOR > 1) 
                                        ? decimator.process(local_chunk) 
                                        : local_chunk;
        dsp_pipeline.process(audio_chunk);

        auto end_audio_process = std::chrono::high_resolution_clock::now();
        double audio_time_ms = std::chrono::duration<double, std::milli>(end_audio_process - start_audio_process).count();
            
        // Đóng gói và Gửi đi
        AudioData data;
        data.audio = audio_chunk;
        data.timestamp = capture_time;
        data.audio_time_ms = audio_time_ms;

        if (on_audio_ready_) {
            on_audio_ready_(data);
        }
    };

    // ==================================================================
    // VÒNG LẶP CHÍNH (MAIN LOOP) - Đã được làm phẳng hoàn toàn
    // ==================================================================
    int heartbeat_counter = 0;
    while (!stop_event_.load(std::memory_order_relaxed)) {
        
        // Bước 1: Thu thập dữ liệu. Nếu thất bại (do tắt app), thoát ngay lập tức.
        if (!fetch_audio_chunk()) {
            break; 
        }

        if (++heartbeat_counter % 15 == 0) { // In ra mỗi ~1 giây
            std::cout << "[DEBUG] DSP Thread van dang hut du lieu tu Mic...\n";
        }

        // Bước 2: Xử lý DSP và Đẩy cho AI
        process_and_dispatch();
    }

    if (stream_) {
        Pa_AbortStream(stream_);
    }
}

void AudioCaptureThread::start() {
    thread_ = std::thread(&AudioCaptureThread::run, this);
}

void AudioCaptureThread::join() {
    if (thread_.joinable()) {
        thread_.join();
    }
}
