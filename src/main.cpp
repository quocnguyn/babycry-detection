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

// Thư viện nội bộ
#include "audio_capture.hpp"
#include "preprocessing/audio_preprocessors.hpp"
#include "preprocessing/mfcc.hpp"
#include "inference_engine.hpp"
#include "thread_safe_queue.hpp"
#include "config.hpp"
#include "output_handler.hpp" // --- THÊM MODULE OUTPUT ---

struct PipelineTrace {
    std::vector<float> features;        
    double capture_timestamp_ms;        
    double dsp_latency_ms;              
    double mfcc_latency_ms;             
};

// --- GLOBALS & QUEUES ---
std::atomic<bool> g_stop_event{false};

// Queue giao tiếp giữa luồng DSP (Core 2) và luồng AI (Core 0,1)
ThreadSafeQueue<PipelineTrace> g_ai_inference_queue(10);

// --- THÊM QUEUE GIAO TIẾP CHO OUTPUT MODULE ---
// Queue giao tiếp giữa luồng AI và luồng Output (Ghi log, cảnh báo)
ThreadSafeQueue<OutputData> g_output_queue(20);

inline double get_now_ms() {
    auto now = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(now.time_since_epoch()).count();
}

void signal_handler(int signum) {
    std::cout << "\n[SYSTEM] Nhan tin hieu tat (" << signum << "). Dang don dep...\n";
    g_stop_event.store(true, std::memory_order_relaxed);
}

void set_thread_affinity_and_priority(pthread_t native_thread, int core_id, int priority, int policy = SCHED_FIFO) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id, &cpuset);
    int rc = pthread_setaffinity_np(native_thread, sizeof(cpu_set_t), &cpuset);
    if (rc != 0) {
        std::cerr << "[WARNING] Khong the set CPU affinity cho Core " << core_id 
                  << ". Loi: " << strerror(rc) << "\n";
    }

    if (policy == SCHED_FIFO || policy == SCHED_RR) {
        sched_param param;
        param.sched_priority = priority;
        rc = pthread_setschedparam(native_thread, policy, &param);
        if (rc != 0) {
            std::cerr << "[WARNING] Khong the set Real-time Priority (" << priority 
                      << "). Chay app bang 'sudo' de bat Hard-RT.\n";
        }
    }
}

// ==========================================
// THREAD 1: AI INFERENCE (Bây giờ đóng vai trò Producer cho Output)
// ==========================================
void ai_inference_task(const std::string& model_path) {
    EngineConfig ai_cfg; ai_cfg.num_threads = 1; 
    InferenceEngine engine(model_path, ai_cfg);

    int inference_count = 0;
    const int WARMUP_RUNS = 5; 

    while (!g_stop_event.load(std::memory_order_relaxed)) {
        auto trace_opt = g_ai_inference_queue.pop(100); 
        
        if (trace_opt) {
            PipelineTrace& trace = *trace_opt;
            inference_count++;
            
            // 1. Chạy TFLite Inference
            double start_infer = get_now_ms();
            const auto* results = engine.predict(trace.features);
            double end_infer = get_now_ms();
            
            double ai_latency_ms = end_infer - start_infer;

            if (results && !results->empty()) {
                // 2. Lấy xác suất khóc (Giả định class 1 là Crying)
                double cry_probability = (*results)[0][0];

                // 3. Đóng gói dữ liệu gửi sang Output Module
                OutputData out_data;
                out_data.audio_time_ms = trace.dsp_latency_ms;
                out_data.mfcc_time_ms  = trace.mfcc_latency_ms;
                out_data.infer_time_ms = ai_latency_ms;
                
                // Quy đổi về GIÂY cho module Output xử lý tính toán End-to-End
                out_data.capture_time  = trace.capture_timestamp_ms / 1000.0; 
                
                // Trạng thái thô (sẽ được ghi đè và làm mượt tại OutputThread)
                out_data.status = "Raw"; 
                out_data.prob = cry_probability;
                out_data.diagnosis = "BabyCry";
                out_data.diag_prob = cry_probability; // Tạm dùng chung nếu chỉ có 1 task

                // 4. Đẩy vào queue cho module Output
                g_output_queue.push(std::move(out_data));
                
                // (Tùy chọn: In log ngắn gọn pha Warm-up ra màn hình)
                if (inference_count <= WARMUP_RUNS) {
                    std::cout << "\033[1;33m[WARM-UP]\033[0m Frame #" << inference_count 
                              << " | Prob: " << cry_probability << "\n";
                }
            }
        }
    }
}

// --- MAIN SYSTEM ORCHESTRATOR ---
int main(int argc, char** argv) {
    std::cout << "=================================================\n";
    std::cout << "  RPI 5 EMBEDDED AI AUDIO PIPELINE (PROD-READY)  \n";
    std::cout << "=================================================\n";

    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);
    
    Pa_Initialize();
    AudioCaptureThread audio_hw(g_stop_event, 0); 

    std::string tflite_model = "/home/admin/Documents/cry-project/test_tflite/data/models/multitask_resnet_babycry_int8.tflite";
    if (argc > 1) {
        tflite_model = argv[1];
    }

    // 1. KHỞI TẠO LUỒNG OUTPUT (Log & Cảnh báo)
    // Chạy đồng thời hoặc chung Core với Main Watchdog
    OutputThread output_module(g_output_queue, g_stop_event, "crying_log.csv", true, false);
    output_module.start();

    // 2. KHỞI TẠO LUỒNG AI (Core 0 & 1)
    std::thread ai_thread(ai_inference_task, tflite_model);
    set_thread_affinity_and_priority(ai_thread.native_handle(), 1, 0, SCHED_OTHER);

    std::cout << "[SYS] Khoi tao DSP Pipeline & MFCC...\n";
    
    MFCCPreprocessor::InitParameters mfcc_params;
    mfcc_params.sr = 16000;
    mfcc_params.fft = 800;
    mfcc_params.hop = 400; 
    mfcc_params.mels = 40;
    mfcc_params.mfcc = 16;
    mfcc_params.target_width = 41; 
    
    MFCCPreprocessor mfcc_extractor(mfcc_params);
    FeatureWindow feature_window(mfcc_params.mfcc, mfcc_params.target_width);
    
    std::vector<float> raw_audio_adapter; 
    const size_t HOP_SIZE = 400; 
    
    const int INFERENCE_HOP_FRAMES = 20; 
    int frames_since_last_inference = 0; 
    bool is_first_inference = true; 

    // (Đoạn Code Tối Ưu Mới: Không dùng erase vector)
    audio_hw.setAudioReadyCallback([&](const AudioData& data) {
        try {
            if (data.audio.empty()) return;
            
            raw_audio_adapter.insert(raw_audio_adapter.end(), data.audio.begin(), data.audio.end());
            size_t process_index = 0;
            
            while (raw_audio_adapter.size() - process_index >= HOP_SIZE) {
                const float* chunk_ptr = raw_audio_adapter.data() + process_index;

                double start_mfcc = get_now_ms();
                const std::vector<float>* frame_mfcc = mfcc_extractor.extract_features(chunk_ptr, HOP_SIZE);
                double end_mfcc = get_now_ms();

                if (frame_mfcc != nullptr) {
                    feature_window.push_frame(*frame_mfcc);

                    if (feature_window.is_ready()) {
                        frames_since_last_inference++;

                        if (is_first_inference || frames_since_last_inference >= INFERENCE_HOP_FRAMES) {
                            const float* tensor_ptr = feature_window.get_normalized_tensor();
                            
                            if (tensor_ptr) {
                                PipelineTrace trace;
                                trace.features.assign(tensor_ptr, tensor_ptr + (16 * 41));
                                
                                double offset_ms = (process_index / 16000.0) * 1000.0;
                                trace.capture_timestamp_ms = (data.timestamp * 1000.0) + offset_ms; 
                                trace.dsp_latency_ms = data.audio_time_ms / (data.audio.size() / (float)HOP_SIZE);
                                trace.mfcc_latency_ms = end_mfcc - start_mfcc;
                                
                                g_ai_inference_queue.push(std::move(trace));
                            }
                            
                            frames_since_last_inference = 0;
                            is_first_inference = false;
                        }
                    }
                }
                process_index += HOP_SIZE;
            }

            if (process_index > 0) {
                raw_audio_adapter.erase(raw_audio_adapter.begin(), raw_audio_adapter.begin() + process_index);
            }
        } 
        catch (const std::exception& e) {
            std::cerr << "\n\033[1;31m[CRITICAL ERROR] Thread Callback Crash: " << e.what() << "\033[0m\n";
        }
    });

    std::cout << "[SYS] Khoi dong luong thu am Hard-RT...\n";
    audio_hw.start();

    // 3. MAIN THREAD ĐÓNG VAI TRÒ MONITOR (Watchdog) - Core 3
    set_thread_affinity_and_priority(pthread_self(), 3, 50, SCHED_RR);

    while (!g_stop_event.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::seconds(2));
        std::cout << "[WATCHDOG] System OK "
                  << "| AI Queue: " << g_ai_inference_queue.size() << "/10 "
                  << "| Output Queue: " << g_output_queue.size() << "/20\n";
    }

    // 4. CLEANUP & SHUTDOWN
    std::cout << "\n[SYS] Cho cac luong ket thuc...\n";
    audio_hw.join();    
    ai_thread.join();   
    output_module.join(); // --- Chờ luồng Output ghi xong các log cuối cùng ---

    std::cout << "[SYS] Shutdown hoan tat. Goodbye!\n";
    return 0;
}