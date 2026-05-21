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

// --- CÁC MODULE NGHIỆP VỤ ---
#include "audio_capture.hpp"
#include "preprocessing/audio_preprocessors.hpp"
#include "preprocessing/mfcc.hpp"
#include "inference_engine.hpp"
#include "thread_safe_queue.hpp"
#include "config.hpp"
#include "output_handler.hpp"

// --- CÁC MODULE DIAGNOSTICS (DI) ---
#include "logging/diagnostics.hpp"
#ifdef ENABLE_DEBUG_TOOLS
    #include "logging/debug_tools.hpp"
#endif

// --- CẤU TRÚC GIAO TIẾP GIỮA CÁC LUỒNG ---
struct PipelineTrace {
    std::vector<float> features;        
    double capture_timestamp_ms;        
    double dsp_latency_ms;              
    double mfcc_latency_ms;             
};

// --- GLOBALS & QUEUES ---
std::atomic<bool> g_stop_event{false};
ThreadSafeQueue<PipelineTrace> g_ai_inference_queue(10);
ThreadSafeQueue<OutputData> g_output_queue(20);

// --- HELPER FUNCTIONS ---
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

// ==========================================
// THREAD 1: AI INFERENCE (AI Luồng Độc Lập)
// ==========================================
void ai_inference_task(const std::string& model_path, std::shared_ptr<ILogger> logger, std::shared_ptr<IProfiler> profiler) {
    EngineConfig ai_cfg; 
    ai_cfg.num_threads = 1; 
    
    // CHỈ Inject Logger vào InferenceEngine (Đã rút Profiler ra)
    InferenceEngine engine(model_path, ai_cfg, logger);

    int inference_count = 0;
    const int WARMUP_RUNS = 5; 

    while (!g_stop_event.load(std::memory_order_relaxed)) {
        auto trace_opt = g_ai_inference_queue.pop(100); 
        
        if (trace_opt) {
            PipelineTrace& trace = *trace_opt;
            inference_count++;
            
            // --- BỌC PROFILER TẠI ĐÂY (VÒNG NGOÀI) ---
            profiler->start_task("AI_Inference");
            const auto* results = engine.predict(trace.features);
            double ai_latency_ms = profiler->end_task("AI_Inference");
            // -----------------------------------------

            if (results && !results->empty()) {
                double cry_probability = (*results)[0][0];

                OutputData out_data;
                out_data.audio_time_ms = trace.dsp_latency_ms;
                out_data.mfcc_time_ms  = trace.mfcc_latency_ms;
                out_data.infer_time_ms = ai_latency_ms; // Lấy từ Profiler vòng ngoài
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
        
        // Tìm thiết bị có chứa định danh chúng ta đã đặt trong .asoundrc
        if (name.find("AI_Custom_Mic") != std::string::npos || name.find("usb_mic_locked") != std::string::npos) {
            logger->info("\033[1;32m[SYS] Tim thay AI Custom Mic tai ID: " + std::to_string(i) + "\033[0m");
            return i;
        }
    }
    
    logger->warn("\033[1;33m[SYS] Khong tim thay AI Custom Mic. Quay ve dung Default Device.\033[0m");
    return Pa_GetDefaultInputDevice(); // Fallback an toàn nếu cấu hình ALSA bị lỗi
}

// ==========================================
// MAIN SYSTEM ORCHESTRATOR
// ==========================================
int main(int argc, char** argv) {
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    // 1. CHỌN PHIÊN BẢN (DI COMPOSITION ROOT)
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
    std::cout << "=================================================\n";
    std::cout << "  RPI 5 EMBEDDED AI AUDIO PIPELINE (PRODUCTION)  \n";
    std::cout << "=================================================\n";
#endif

    // 2. KHỞI TẠO CÁC MODULE CƠ BẢN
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

    // Giữ Profiler ở AudioCaptureThread nếu bạn muốn profile DSP Hardware
    AudioCaptureThread audio_hw(g_stop_event, ai_device_id, system_logger, system_profiler); 

    std::string tflite_model = "/home/admin/Documents/cry-project/test_tflite/data/models/multitask_resnet_babycry_int8.tflite";
    if (argc > 1) {
        tflite_model = argv[1];
    }

    // 3. KHỞI TẠO OUTPUT & AI
    OutputThread output_module(g_output_queue, g_stop_event, "crying_log.csv", true, false, system_logger);
    output_module.start();

    std::thread ai_thread(ai_inference_task, tflite_model, system_logger, system_profiler);
    set_thread_affinity_and_priority(ai_thread.native_handle(), 1, 0, SCHED_OTHER);

    system_logger->info("[SYS] Khoi tao DSP Pipeline & MFCC...");
    
    MFCCPreprocessor::InitParameters mfcc_params;
    mfcc_params.sr = 16000;
    mfcc_params.fft = 800;
    mfcc_params.hop = 400; 
    mfcc_params.mels = 40;
    mfcc_params.mfcc = 16;
    mfcc_params.target_width = 41; 
    
    // CHỈ Inject Logger vào MFCC (Đã rút Profiler ra)
    MFCCPreprocessor mfcc_extractor(mfcc_params, system_logger);
    FeatureWindow feature_window(mfcc_params.mfcc, mfcc_params.target_width);
    
    std::vector<float> raw_audio_adapter; 
    const size_t HOP_SIZE = 400; 
    const int INFERENCE_HOP_FRAMES = 20; 
    int frames_since_last_inference = 0; 
    bool is_first_inference = true;

	// Cấp phát sẵn 48000 phần tử (tương đương 3 giây audio ở 16kHz) để tránh Malloc/Free trên Heap
    std::vector<float> sliding_buffer(48000, 0.0f);
    size_t adapter_read_pos = 0;
    size_t adapter_write_pos = 0;

    // 4. BỌC PROFILER VÀ CHUẨN BỊ CALLBACK TẠI VÒNG NGOÀI
    audio_hw.setAudioReadyCallback([&](const AudioData& data) {
        try {
            if (data.audio.empty()) return;
            
            size_t new_data_size = data.audio.size();

            // BƯỚC 1: KIỂM TRA TRÀN VÀ DỊCH CHUYỂN PHẦN DƯ (SLIDE)
            // Nếu nạp thêm data mới mà vượt quá sức chứa, ta kéo phần dư về đầu
            if (adapter_write_pos + new_data_size > sliding_buffer.size()) {
                size_t residual = adapter_write_pos - adapter_read_pos;
                
                // Chỉ copy khối phần dư (luôn < HOP_SIZE) bằng memmove
                if (residual > 0) {
                    std::memmove(sliding_buffer.data(), 
                                 sliding_buffer.data() + adapter_read_pos, 
                                 residual * sizeof(float));
                }
                adapter_read_pos = 0;
                adapter_write_pos = residual;
                
                // Đề phòng trường hợp hiếm: chunk mới lớn hơn cả tổng capacity
                if (adapter_write_pos + new_data_size > sliding_buffer.size()) {
                    sliding_buffer.resize(adapter_write_pos + new_data_size + HOP_SIZE);
                }
            }
            
            // BƯỚC 2: COPY DATA MỚI VÀO BUFFER (Zero-Allocation)

            std::memcpy(sliding_buffer.data() + adapter_write_pos, 
                        data.audio.data(), 
                        new_data_size * sizeof(float));
            adapter_write_pos += new_data_size;
            
            size_t local_process_idx = 0; 

            // BƯỚC 3: XỬ LÝ DSP BẰNG CON TRỎ TRỰC TIẾP
            while (adapter_write_pos - adapter_read_pos >= HOP_SIZE) {
                const float* chunk_ptr = sliding_buffer.data() + adapter_read_pos;

                // --- BỌC PROFILER TẠI ĐÂY ---
                system_profiler->start_task("MFCC_Extract");
                const std::vector<float>* frame_mfcc = mfcc_extractor.extract_features(chunk_ptr, HOP_SIZE);
                double current_mfcc_latency = system_profiler->end_task("MFCC_Extract");
                // ----------------------------

                if (frame_mfcc != nullptr) {
                    feature_window.push_frame(*frame_mfcc);

                    if (feature_window.is_ready()) {
                        frames_since_last_inference++;

                        if (is_first_inference || frames_since_last_inference >= INFERENCE_HOP_FRAMES) {
                            const float* tensor_ptr = feature_window.get_normalized_tensor();
                            
                            if (tensor_ptr) {
                                PipelineTrace trace;
                                trace.features.assign(tensor_ptr, tensor_ptr + (16 * 41));
                                
                                double offset_ms = (local_process_idx / 16000.0) * 1000.0;
                                trace.capture_timestamp_ms = (data.timestamp * 1000.0) + offset_ms; 
                                trace.dsp_latency_ms = data.audio_time_ms / (data.audio.size() / (float)HOP_SIZE);
                                trace.mfcc_latency_ms = current_mfcc_latency;
                                
                                g_ai_inference_queue.push(std::move(trace));
                            }
                            
                            frames_since_last_inference = 0;
                            is_first_inference = false;
                        }
                    }
                }
                adapter_read_pos += HOP_SIZE;    // Trượt đầu đọc
                local_process_idx += HOP_SIZE;   // Tăng offset
            }
        }
        catch (const std::exception& e) {
            system_logger->error("\033[1;31m[CRITICAL ERROR] Thread Callback Crash: " + std::string(e.what()) + "\033[0m");
        }
    });

    system_logger->info("[SYS] Khoi dong luong thu am Hard-RT...");
    audio_hw.start();

    // 5. MAIN THREAD ĐÓNG VAI TRÒ MONITOR (Watchdog) - Core 3
    set_thread_affinity_and_priority(pthread_self(), 3, 50, SCHED_RR);

    while (!g_stop_event.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::seconds(2));

    #ifdef ENABLE_DEBUG_TOOLS
        // Nếu bạn đã tích hợp hàm get_and_reset_max_cb_latency() vào audio_capture
        uint64_t max_hw_latency = audio_hw.get_and_reset_max_cb_latency();
        system_logger->info("\033[1;32m[WATCHDOG] Max HW Latency: " + std::to_string(max_hw_latency) + " ns\033[0m");
    #endif

        system_logger->info("[WATCHDOG] System OK | AI Q: " + std::to_string(g_ai_inference_queue.size()) + "/10 " + 
                            " | Out Q: " + std::to_string(g_output_queue.size()) + "/20");
    }

    // 6. CLEANUP & SHUTDOWN
    system_logger->info("\n[SYS] Cho cac luong ket thuc...");
    audio_hw.join();    
    ai_thread.join();   
    output_module.join(); 

    system_logger->info("[SYS] Shutdown hoan tat. Goodbye!");
    return 0;
}