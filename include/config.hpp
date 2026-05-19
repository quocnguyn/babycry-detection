#pragma once
#include <string>
#include <vector>
#include <cmath>

namespace Config {
    // SAMPLE_RATE = 16000
    // N_MFCC = 16 
    // FRAME_LENGTH_MS = 50 
    // HOP_LENGTH_PERCENT = 0.5 

    // N_FFT = int(SAMPLE_RATE * FRAME_LENGTH_MS / 1000)
    // HOP_LENGTH = int(N_FFT * HOP_LENGTH_PERCENT)
    // INPUT_SHAPE = (16, 41, 1)
    // --- AUDIO CONFIG ---
    constexpr size_t SAMPLE_RATE = 16000;
    constexpr double FRAME_LENGTH_SEC = 1.0;
    constexpr double OVERLAP_SEC = 0.5;
    constexpr size_t HW_SAMPLE_RATE = 16000; // 48000;
    constexpr size_t CHUNK_SAMPLES = static_cast<size_t>(OVERLAP_SEC * HW_SAMPLE_RATE);
    constexpr size_t DOWNSAMPLE_FACTOR = HW_SAMPLE_RATE / SAMPLE_RATE;
    // 2. Kích thước khối lấy từ phần cứng
    
    // --- NOISE REDUCTION CONFIG ---
    constexpr double BPF_LOWCUT_FREQ = 250.0;
    constexpr double BPF_HIGHCUT_FREQ = 4500.0;
    constexpr double ZCR_MIN_THRESHOLD = 0.07;
    
    // --- AGC CONFIG ---
    constexpr double TARGET_RMS = 0.05;
    constexpr double MAX_GAIN = 10.0;
    constexpr double MIN_GAIN = 0.1;
    constexpr double ATTACK_TIME = 0.01;
    constexpr double RELEASE_TIME = 0.5;
    
    inline double GetAlphaAttack() { return std::exp(-1.0 / (SAMPLE_RATE * ATTACK_TIME)); }
    inline double GetAlphaRelease() { return std::exp(-1.0 / (SAMPLE_RATE * RELEASE_TIME)); }
    
    // --- MFCC CONFIG ---
    // 1. Định nghĩa chuẩn đầu vào của AI
    constexpr size_t FRAME_LENGTH_MS = 50;
    constexpr size_t N_FFT = static_cast<size_t>(SAMPLE_RATE * 1e-3 * FRAME_LENGTH_MS);
    
    constexpr double HOP_PERCENT = 0.5; // 50% overlap
    constexpr size_t MFCC_TARGET_HOP = static_cast<size_t>(N_FFT * HOP_PERCENT);
    constexpr size_t N_MFCC = 16;
    constexpr size_t HW_PROCESS_CHUNK = MFCC_TARGET_HOP * DOWNSAMPLE_FACTOR;
    // --- PATHS ---
    const std::string INFERENCE_LOG_PATH = "inference_logs";
    const std::string SYSTEM_LOG_PATH = "system_logs";
}