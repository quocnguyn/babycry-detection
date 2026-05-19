#pragma once
#include <vector>
#include <string>
#include <memory>
#include "kissfft/kiss_fftr.h"
#include "logging/diagnostics.hpp"

struct KissFftDeleter {
    void operator()(kiss_fftr_cfg p) const { free(p); }
};

// ==========================================
// FEATURE WINDOW CLASS (Giữ nguyên)
// ==========================================
class FeatureWindow {
private:
    int n_mfcc;
    int target_width;
    int total_size;
    int current_frames;

    std::vector<float> window_buffer; 
    std::vector<float> output_tensor; 
    std::vector<double> sum_coeffs;
    std::vector<double> sum_sq_coeffs;
    std::vector<float> cached_means;
    std::vector<float> cached_inv_stds;

public:
    FeatureWindow(int mfcc_bins, int frames);
    void push_frame(const std::vector<float>& single_frame);
    bool is_ready() const;
    const float* get_normalized_tensor();
};

// ==========================================
// MFCC PREPROCESSOR CLASS
// ==========================================
class MFCCPreprocessor {
public:
    struct InitParameters {
        size_t sr = 16000;
        size_t fft = 800;
        size_t hop = 400;         
        size_t mels = 40;
        size_t mfcc = 16;
        size_t target_width = 41; 
    };

    explicit MFCCPreprocessor(const InitParameters& params,
                              std::shared_ptr<ILogger> logger);
    
    MFCCPreprocessor(const MFCCPreprocessor&) = delete;
    MFCCPreprocessor& operator=(const MFCCPreprocessor&) = delete;

    const std::vector<float>* extract_features(const float* raw_audio_data, size_t length);

private:
    std::shared_ptr<ILogger> logger_;

    size_t n_fft, hop_length, n_mels, n_mfcc, num_fft_bins;
    size_t samples_ingested = 0; // Thêm biến đếm số mẫu đã nạp
    
    // 1. Cấu trúc Ma Trận Thưa (Sparse Matrix) cho Mel
    struct SparseMelFilter {
        int start_bin;
        int num_bins;
        std::vector<float> weights;
    };
    std::vector<SparseMelFilter> sparse_filterbank;
    
    // 2. Con trỏ tĩnh trỏ thẳng vào vùng nhớ hằng số của DCT
    const float* dct_matrix;     
    std::vector<float> window;
    
    std::unique_ptr<kiss_fftr_state, KissFftDeleter> fft_config;

    // --- STREAMING STATE BUFFERS ---
    float prev_sample;
    std::vector<float> ring_buffer;
    
    // --- DSP PIPELINE BUFFERS ---
    std::vector<float> power_spec_buf;
    std::vector<float> log_mels_buf;
    std::vector<float> mfccs_buf;
    
    std::vector<kiss_fft_scalar> frame_buf;
    std::vector<kiss_fft_cpx> fft_out_buf;
    
    void compute_power_spectrum(); 
    void compute_log_mel_energies(); 
    void compute_dct();
};