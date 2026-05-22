/**
 * @file main.cpp
 * @brief Production-Level Embedded AI Pipeline for Raspberry Pi 5
 * @note Yêu cầu chạy với quyền root (sudo) để có thể set SCHED_FIFO (Real-time priority)
 */

#include <iostream>
#include <thread>
#include <atomic>
#include <vector>
#include <csignal>
#include <chrono>
#include <pthread.h>
#include <sched.h>
#include <cstring>
#include <iomanip>

#include "audio_capture.hpp"
#include "preprocessing/audio_preprocessors.hpp"
#include "preprocessing/audio_stream_adapter.hpp"
#include "preprocessing/mfcc.hpp"
#include "inference_engine.hpp"
#include "thread_safe_queue.hpp"
#include "config.hpp"
#include "output_handler.hpp"

#include "logging/diagnostics.hpp"
#ifdef ENABLE_DEBUG_TOOLS
    #include "logging/debug_tools.hpp"
#endif

// --- GLOBALS & QUEUES ---
std::atomic<bool> g_stop_event{false};
ThreadSafeQueue<PipelineTrace> g_ai_inference_queue(Config::AI::INFERENCE_QUEUE_SIZE);
ThreadSafeQueue<OutputData> g_output_queue(Config::System::OUTPUT_QUEUE_SIZE);

inline double get_now_ms() {
    auto now = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(now.time_since_epoch()).count();
}

void signal_handler(int signum) {
    g_stop_event.store(true, std::memory_order_relaxed);
}

void set_thread_affinity_and_priority(pthread_t native_thread, int core_id, int priority, int policy = SCHED_FIFO) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id, &cpuset);
    pthread_setaffinity_np(native_thread, sizeof(cpu_set_t), &cpuset);

    if (policy == SCHED_FIFO || policy == SCHED_RR) {
        sched_param param;
        param.sched_priority = priority;
        pthread_setschedparam(native_thread, policy, &param);
    }
}

void ai_inference_task(const std::string& model_path, std::shared_ptr<ILogger> logger, std::shared_ptr<IProfiler> profiler) {
    EngineConfig ai_cfg; 
    ai_cfg.num_threads = Config::Threading::AI_THREADS; 
    
    InferenceEngine engine(model_path, ai_cfg, logger);

    int inference_count = 0;
    const int WARMUP_RUNS = Config::AI::WARMUP_RUNS; 

    while (!g_stop_event.load(std::memory_order_relaxed)) {
        auto trace_opt = g_ai_inference_queue.pop(Config::System::QUEUE_POP_TIMEOUT_MS); 
        
        if (trace_opt) {
            PipelineTrace& trace = *trace_opt;
            inference_count++;
            
            profiler->start_task("AI_Inference");
            const auto* results = engine.predict(trace.features);
            double ai_latency_ms = profiler->end_task("AI_Inference");

            if (results && !results->empty()) {
                double cry_probability = (*results)[0][0];

                OutputData out_data;
                out_data.audio_time_ms = trace.dsp_latency_ms;
                out_data.mfcc_time_ms  = trace.mfcc_latency_ms;
                out_data.infer_time_ms = ai_latency_ms;
                out_data.capture_time  = trace.capture_timestamp_ms / 1000.0; 
                out_data.status = "Raw"; 
                out_data.prob = cry_probability;
                out_data.diagnosis = "BabyCry";
                out_data.diag_prob = cry_probability; 

                g_output_queue.push(std::move(out_data));
                
                if (inference_count <= WARMUP_RUNS) {
                    logger->info("\033[1;33m[WARM-UP]\033[0m Frame #" + std::to_string(inference_count) + 
                                 " | Prob: " + std::to_string(cry_probability));
                }
            }
        }
    }
}

int get_ai_mic_id(std::shared_ptr<ILogger> logger) {
    int numDevices = Pa_GetDeviceCount();
    for (int i = 0; i < numDevices; i++) {
        const PaDeviceInfo* deviceInfo = Pa_GetDeviceInfo(i);
        if (deviceInfo == nullptr) continue;
        std::string name(deviceInfo->name);
        
        if (name.find("AI_Custom_Mic") != std::string::npos || name.find("usb_mic_locked") != std::string::npos) {
            logger->info("\033[1;32m[SYS] Tim thay AI Custom Mic tai ID: " + std::to_string(i) + "\033[0m");
            return i;
        }
    }
    logger->warn("\033[1;33m[SYS] Khong tim thay AI Custom Mic. Quay ve dung Default Device.\033[0m");
    return Pa_GetDefaultInputDevice();
}

int main(int argc, char** argv) {
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    std::shared_ptr<ILogger> system_logger;
    std::shared_ptr<IProfiler> system_profiler;

#ifdef ENABLE_DEBUG_TOOLS
    system_logger = std::make_shared<AsyncLogger>();
    system_profiler = std::make_shared<AsyncProfiler>(system_logger);
    system_logger->info("\033[1;36m=================================================\033[0m");
    system_logger->info("\033[1;36m  RPI 5 EMBEDDED AI AUDIO PIPELINE (DEBUG MODE)  \033[0m");
    system_logger->info("\033[1;36m=================================================\033[0m");
#else
    system_logger = std::make_shared<NullLogger>();
    system_profiler = std::make_shared<NullProfiler>();
#endif

    // 2. KHỞI TẠO LUỒNG THU ÂM
    Pa_Initialize();

    int numDevices = Pa_GetDeviceCount();
    std::cout << "--- DANH SACH THIET BI PORTAUDIO ---\n";
    for (int i = 0; i < numDevices; i++) {
        const PaDeviceInfo* deviceInfo = Pa_GetDeviceInfo(i);
        std::cout << "ID: " << i 
                << " | Name: " << deviceInfo->name 
                << " | Max Input Channels: " << deviceInfo->maxInputChannels 
                << " | Default Sample Rate: " << deviceInfo->defaultSampleRate << "\n";
    }
    std::cout << "------------------------------------\n";

    int ai_device_id = get_ai_mic_id(system_logger);
    AudioCaptureThread audio_hw(g_stop_event, ai_device_id, system_logger, system_profiler); 

    std::string tflite_model = "/home/admin/Documents/cry-project/test_tflite/data/models/multitask_resnet_babycry_int8.tflite";
    if (argc > 1) {
        tflite_model = argv[1];
    }

    // 3. KHỞI TẠO OUTPUT & AI
    OutputThread output_module(g_output_queue, g_stop_event, "crying_log.csv", true, false, system_logger);
    output_module.start();

    std::thread ai_thread(ai_inference_task, tflite_model, system_logger, system_profiler);
    set_thread_affinity_and_priority(ai_thread.native_handle(), Config::Threading::CORE_AI, Config::Threading::PRIO_AI, SCHED_OTHER);

    system_logger->info("[SYS] Khoi tao DSP Pipeline & MFCC...");
    
    MFCCPreprocessor::InitParameters mfcc_params;
    mfcc_params.sr = Config::MFCC::SAMPLE_RATE;
    mfcc_params.fft = Config::MFCC::N_FFT;
    mfcc_params.hop = Config::MFCC::TARGET_HOP; 
    mfcc_params.mels = Config::MFCC::N_MELS;
    mfcc_params.mfcc = Config::MFCC::N_MFCC;
    mfcc_params.target_width = Config::MFCC::TARGET_WIDTH; 
    
    MFCCPreprocessor mfcc_extractor(mfcc_params, system_logger);
    FeatureWindow feature_window(mfcc_params.mfcc, mfcc_params.target_width);
    
    const size_t HOP_SIZE = Config::MFCC::TARGET_HOP; 
    const int INFERENCE_HOP_FRAMES = Config::AI::INFERENCE_HOP_FRAMES; 
    int frames_since_last_inference = 0; 
    bool is_first_inference = true;

    std::vector<float> sliding_buffer(Config::Audio::SLIDING_BUFFER_CAPACITY, 0.0f);
    size_t adapter_read_pos = 0;
    size_t adapter_write_pos = 0;

	AudioStreamAdapter stream_adapter(system_logger, system_profiler);
    // 4. CHUẨN BỊ CALLBACK TẠI VÒNG NGOÀI
    audio_hw.setAudioReadyCallback([&](const AudioData& data) {
        stream_adapter.process(data);
    });

	// Khi Adapter xử lý xong Tensor -> Đẩy vào Hàng đợi AI
    stream_adapter.setTraceCallback([&](PipelineTrace&& trace) {
        g_ai_inference_queue.push(std::move(trace));
    });

    system_logger->info("[SYS] Khoi dong luong thu am Hard-RT...");
    audio_hw.start();

    set_thread_affinity_and_priority(pthread_self(), Config::Threading::CORE_WATCHDOG, Config::Threading::PRIO_WATCHDOG, SCHED_RR);

    while (!g_stop_event.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::seconds(Config::System::WATCHDOG_SLEEP_SEC));

    #ifdef ENABLE_DEBUG_TOOLS
        uint64_t max_hw_latency = audio_hw.get_and_reset_max_cb_latency();
        system_logger->info("\033[1;32m[WATCHDOG] Max HW Latency: " + std::to_string(max_hw_latency) + " ns\033[0m");
    #endif

        system_logger->info("[WATCHDOG] System OK | AI Q: " + std::to_string(g_ai_inference_queue.size()) + "/" + std::to_string(Config::AI::INFERENCE_QUEUE_SIZE) + 
                            " | Out Q: " + std::to_string(g_output_queue.size()) + "/" + std::to_string(Config::System::OUTPUT_QUEUE_SIZE));
    }

    // 6. CLEANUP & SHUTDOWN
    system_logger->info("\n[SYS] Cho cac luong ket thuc...");
    audio_hw.join();    
    ai_thread.join();   
    output_module.join(); 

    system_logger->info("[SYS] Shutdown hoan tat. Goodbye!");
    return 0;
}