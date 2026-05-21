#include "preprocessing/mfcc.hpp"
#include <iostream>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <stdexcept>
#include <limits>
#include <arm_neon.h>
#include "dsp_constants.hpp" // Nhúng ma trận tĩnh từ Python

#if defined(__GNUC__) || defined(__clang__)
  #define RESTRICT __restrict__
#elif defined(_MSC_VER)
  #define RESTRICT __restrict
#else
  #define RESTRICT
#endif

// ==========================================
// HELPER FUNCTIONS (An toàn theo chuẩn C++)
// ==========================================

/*
EXPLAINATION:

\-----------------------------------------------------------------------
| 1 bit sign |   8 bits exponent   |         23 bits mantissa        |                         
\-----------------------------------------------------------------------

Công thức tính log10(x) dựa trên việc giải mã trực tiếp cấu trúc số dấu phẩy động IEEE 754:
V = (-1)^S * (1 + M) * 2^(E - 127)
Trong đó:
- S là bit dấu (0 cho dương, 1 cho âm)
- E là phần mũ (exponent) đã được bù (bias) 127
- M là phần mantissa (fraction) được biểu diễn dưới dạng 1.M (với M là phần sau dấu thập phân)
Để tính log10(x), ta có thể chuyển đổi log10(x) = log2(x) * log10(2).
Công thức log2(x) có thể được xấp xỉ bằng cách sử dụng phần mũ và mantissa:
log2(x) = E - 127 + log2(1 + M)
Ta có thể xấp xỉ log2(1 + M) bằng một hàm tuyến tính, vì M nằm trong khoảng [0, 1).
Chọn hàm y = M + 0.0430357 để xấp xỉ y = log2(1 + M) với sai số rất nhỏ trong khoảng này.
Do đó, ta có: log2(x) ≈ (E - 127) + (M + 0.0430357) ≈ E + M - 126.9569643
Khi đưa 31 bits (E và M) về kiểu số nguyên, ta có:
I = (E * 2^23) + (M * 2^23)
  = (E + M) * 2^23
Suy ra: E + M ≈ I / 2^23 => log2(x) ≈ (I / 2^23) - 126.9569643
Cuối cùng, để đổi từ log2 sang log10, ta nhân với log10(2) ≈ 0.30102999566.

*/
inline float fast_log10(float x) {
    // Đọc 32 bits dưới dạng số nguyên I
    uint32_t i;
    std::memcpy(&i, &x, sizeof(i)); 

    // Ép về lại kiểu float để chuẩn bị làm toán
    float y = static_cast<float>(i);

    // log2 = I * 2^-23 - 126.9569643
    y *= 1.1920928955078125e-7f;
    y -= 126.9569643f;

    // log10(x) = log2(x) * log10(2)
    return y * 0.30102999566f; 
}

// ==========================================
// FEATURE WINDOW IMPLEMENTATION (Đã tối ưu Cache Stride-1)
// ==========================================
FeatureWindow::FeatureWindow(int mfcc_bins, int frames) 
    : n_mfcc(mfcc_bins), target_width(frames), current_frames(0) 
{
    total_size = n_mfcc * target_width;
    window_buffer.assign(total_size, 0.0f);
    output_tensor.assign(total_size, 0.0f);
    sum_coeffs.assign(n_mfcc, 0.0);
    sum_sq_coeffs.assign(n_mfcc, 0.0);
    cached_means.assign(n_mfcc, 0.0f);
    cached_inv_stds.assign(n_mfcc, 0.0f);
}

void FeatureWindow::push_frame(const std::vector<float>& single_frame) {
    if (single_frame.empty()) return;

	if (current_frames == target_width) {
		#if defined(__clang__)
			#pragma unroll 4
		#elif defined(__GNUC__)
			#pragma GCC unroll 4
		#endif
        for (int k = 0; k < n_mfcc; ++k) {
            float old_val = window_buffer[k]; 
            sum_coeffs[k] -= old_val;
            sum_sq_coeffs[k] -= (static_cast<double>(old_val) * old_val);
        }
    }

    int shift_size = total_size - n_mfcc;
    std::memmove(window_buffer.data(), window_buffer.data() + n_mfcc, shift_size * sizeof(float));
    std::memcpy(window_buffer.data() + shift_size, single_frame.data(), n_mfcc * sizeof(float));

	#if defined(__clang__)
        #pragma unroll 4
	#elif defined(__GNUC__)
		#pragma GCC unroll 4
	#endif
    for (int k = 0; k < n_mfcc; ++k) {
        float new_val = single_frame[k];
        sum_coeffs[k] += new_val;
        sum_sq_coeffs[k] += (static_cast<double>(new_val) * new_val);
    }

    if (current_frames < target_width) current_frames++;
}

bool FeatureWindow::is_ready() const {
    return current_frames == target_width;
}

const float* FeatureWindow::get_normalized_tensor() {
    if (!is_ready()) return nullptr;

	#if defined(__clang__)
        #pragma unroll 4
	#elif defined(__GNUC__)
		#pragma GCC unroll 4
	#endif
    for (int k = 0; k < n_mfcc; ++k) {
        double mean = sum_coeffs[k] / target_width;
        float f_variance = static_cast<float>(
            std::max((sum_sq_coeffs[k] / target_width) - (mean * mean), 1e-8)
        );
        cached_means[k] = static_cast<float>(mean);
        cached_inv_stds[k] = 1.0f / std::sqrt(f_variance);
    }

    const float* RESTRICT p_in = window_buffer.data();
    float* RESTRICT p_out = output_tensor.data();
    const float* RESTRICT p_mean = cached_means.data();
    const float* RESTRICT p_inv_std = cached_inv_stds.data();

	#if defined(__clang__)
        #pragma unroll 4
	#elif defined(__GNUC__)
		#pragma GCC unroll 4
	#endif
    for (int i = 0; i < target_width; ++i) {
        int frame_offset = i * n_mfcc;
        for (int k = 0; k < n_mfcc; ++k) {
            p_out[frame_offset + k] = (p_in[frame_offset + k] - p_mean[k]) * p_inv_std[k];
        }
    }
    
    return output_tensor.data();
}

// ==========================================
// MFCC PREPROCESSOR IMPLEMENTATION
// ==========================================

MFCCPreprocessor::MFCCPreprocessor(const InitParameters& params, 
                                 std::shared_ptr<ILogger> logger)
    : n_fft(params.fft), hop_length(params.hop), 
      n_mels(params.mels), n_mfcc(params.mfcc), logger_(std::move(logger))
{
    num_fft_bins = n_fft / 2 + 1;
    
    // 1. Quét mảng tĩnh từ Python để xây dựng Ma Trận Thưa (Sparse Matrix)
    sparse_filterbank.resize(n_mels);
    for (size_t mel = 0; mel < n_mels; ++mel) {
        int first_nonzero = -1;
        int last_nonzero = -1;
        
        for (size_t bin = 0; bin < num_fft_bins; ++bin) {
            float val = DSPWeights::PRECOMPUTED_MEL_FILTERBANK[mel * num_fft_bins + bin];
            if (val > 1e-6f) { // Cắt bỏ các bin năng lượng 0
                if (first_nonzero == -1) first_nonzero = bin;
                last_nonzero = bin;
            }
        }
        
        if (first_nonzero != -1) {
            sparse_filterbank[mel].start_bin = first_nonzero;
            sparse_filterbank[mel].num_bins = last_nonzero - first_nonzero + 1;
            sparse_filterbank[mel].weights.assign(
                &DSPWeights::PRECOMPUTED_MEL_FILTERBANK[mel * num_fft_bins + first_nonzero],
                &DSPWeights::PRECOMPUTED_MEL_FILTERBANK[mel * num_fft_bins + last_nonzero + 1]
            );
        }
    }
    
    // 2. Gán con trỏ DCT thẳng vào mảng tĩnh (Tốn 0 us, không copy)
    dct_matrix = DSPWeights::PRECOMPUTED_DCT_MATRIX;
    
    // 3. Khởi tạo Hamming Window và KissFFT
    window.resize(n_fft, 0.0f);
    for (size_t i = 0; i < n_fft; ++i) {
        window[i] = 0.54f - 0.46f * std::cos(2.0f * M_PI * i / n_fft);
    }
    fft_config.reset(kiss_fftr_alloc(n_fft, 0, nullptr, nullptr));

    prev_sample = 0.0f;
    ring_buffer.assign(n_fft, 0.0f);
    
    power_spec_buf.resize(num_fft_bins, 0.0f);
    log_mels_buf.resize(n_mels, 0.0f);
    mfccs_buf.resize(n_mfcc, 0.0f);

    frame_buf.resize(n_fft);
    fft_out_buf.resize(num_fft_bins);

    logger_->info("[MFCC] Initialized with sr=" + std::to_string(params.sr) + ", mels=" + std::to_string(params.mels));
}

void MFCCPreprocessor::compute_power_spectrum() {
	const float* RESTRICT p_ring = ring_buffer.data();
	const float* RESTRICT p_win = window.data();
	float* RESTRICT p_frame = frame_buf.data();

	#if defined(__clang__)
		#pragma unroll 4
	#elif defined(__GNUC__)
		#pragma GCC unroll 4
	#endif
	for (size_t j = 0; j < n_fft; ++j) {
		p_frame[j] = p_ring[j] * p_win[j];
	}
    kiss_fftr(fft_config.get(), frame_buf.data(), fft_out_buf.data());
	size_t j = 0;
	#ifdef __ARM_NEON
	// Tính 4 bins (gồm 8 giá trị float r, i) cùng lúc
	for (; j + 3 < num_fft_bins; j += 4) {
		// Load 4 số phức {r0,i0, r1,i1} và {r2,i2, r3,i3}
		float32x4x2_t v_cpx = vld2q_f32(reinterpret_cast<const float*>(&fft_out_buf[j]));

		// Bình phương phần thực và phần ảo
		float32x4_t v_real_sq = vmulq_f32(v_cpx.val[0], v_cpx.val[0]);
		float32x4_t v_imag_sq = vmulq_f32(v_cpx.val[1], v_cpx.val[1]);

		// Cộng lại: R^2 + I^2
		float32x4_t v_power = vaddq_f32(v_real_sq, v_imag_sq);

		vst1q_f32(&power_spec_buf[j], v_power);
	}
	#endif
	// Xử lý nốt phần dư
	for (; j < num_fft_bins; ++j) {
		power_spec_buf[j] = (fft_out_buf[j].r * fft_out_buf[j].r) + (fft_out_buf[j].i * fft_out_buf[j].i);
	}
}

void MFCCPreprocessor::compute_log_mel_energies() {
    float max_db = -std::numeric_limits<float>::infinity(); 

    const float* RESTRICT p_spec = power_spec_buf.data();
    float* RESTRICT p_log_mels = log_mels_buf.data();

    for (size_t mel = 0; mel < n_mels; ++mel) {
        float energy = 0.0f;
        const auto& filter = sparse_filterbank[mel];
        
        // TỐI ƯU CỰC ĐOAN: Bỏ qua hàng trăm phép nhân 0, chỉ nhân vùng có dữ liệu
        const float* RESTRICT p_spec_region = &p_spec[filter.start_bin];
        const float* RESTRICT p_weight = filter.weights.data();
        
        for (int i = 0; i < filter.num_bins; ++i) {
            energy += p_spec_region[i] * p_weight[i];
        }
        
        float db_val = 10.0f * fast_log10(std::max(energy, 1e-10f));
        p_log_mels[mel] = db_val;
        if (db_val > max_db) max_db = db_val;
    }

    float db_threshold = max_db - 80.0f;
    for (size_t mel = 0; mel < n_mels; ++mel) {
        if (p_log_mels[mel] < db_threshold) {
            p_log_mels[mel] = db_threshold;
        }
    }
}

void MFCCPreprocessor::compute_dct() {
    const float* RESTRICT p_log_mels = log_mels_buf.data();
    float* RESTRICT p_mfccs = mfccs_buf.data();
    const float* RESTRICT p_dct = dct_matrix; // Lấy từ mảng tĩnh

	for (size_t k = 0; k < n_mfcc; ++k) {
        float sum = 0.0f;
        const float* RESTRICT current_dct_row = p_dct + (k * n_mels);
        size_t n = 0;

        #ifdef __ARM_NEON
        // 1. Dùng 2 thanh ghi độc lập để triệt tiêu độ trễ (latency) của CPU
        float32x4_t v_sum1 = vdupq_n_f32(0.0f);
        float32x4_t v_sum2 = vdupq_n_f32(0.0f);
        
        // 2. VÒNG LẶP NEON MỞ CUỘN: Xử lý 8 bins mỗi chu kỳ
        #if defined(__clang__)
            #pragma unroll 2
        #elif defined(__GNUC__)
            #pragma GCC unroll 2
        #endif
        for (; n + 7 < n_mels; n += 8) { 
            // Tải 8 giá trị Mel (vào 2 thanh ghi)
            float32x4_t v_mel1 = vld1q_f32(&p_log_mels[n]);
            float32x4_t v_mel2 = vld1q_f32(&p_log_mels[n + 4]);
            
            // Tải 8 giá trị DCT (vào 2 thanh ghi)
            float32x4_t v_dct1 = vld1q_f32(&current_dct_row[n]);
            float32x4_t v_dct2 = vld1q_f32(&current_dct_row[n + 4]);
            
            // Tính FMA ĐỘC LẬP (CPU sẽ chạy 2 lệnh này song song trên phần cứng)
            v_sum1 = vmlaq_f32(v_sum1, v_mel1, v_dct1);
            v_sum2 = vmlaq_f32(v_sum2, v_mel2, v_dct2);
        }

        // 3. Gộp 2 luồng tích lũy lại thành 1
        v_sum1 = vaddq_f32(v_sum1, v_sum2);

        // 4. Xử lý khối 4 phần tử dư (Nếu n_mels = 44, nó chạy 40 phần tử ở trên và 4 ở đây)
        for (; n + 3 < n_mels; n += 4) {
            float32x4_t v_mel = vld1q_f32(&p_log_mels[n]);
            float32x4_t v_dct = vld1q_f32(&current_dct_row[n]);
            v_sum1 = vmlaq_f32(v_sum1, v_mel, v_dct);
        }

        // 5. Cộng ngang (Horizontal Add) 4 phần tử cuối cùng
        #if defined(__aarch64__)
            sum += vaddvq_f32(v_sum1); 
        #else
            float temp[4];
            vst1q_f32(temp, v_sum1);
            sum += temp[0] + temp[1] + temp[2] + temp[3];
        #endif
        #endif

        // 6. Fallback cho các phần tử ở cuối mảng (Ví dụ n_mels = 41,42,43)
        for (; n < n_mels; ++n) {
            sum += p_log_mels[n] * current_dct_row[n]; 
        }
        
        p_mfccs[k] = sum;
    }
}

const std::vector<float>* MFCCPreprocessor::extract_features(const float* raw_audio_data, size_t length) {
    if (length != hop_length) {
        throw std::invalid_argument("Input audio size must be equal to hop_length!");
    }

    // 1. Dịch chuyển mảng cũ
    const int overlap = static_cast<int>(n_fft) - static_cast<int>(hop_length);
    std::memmove(ring_buffer.data(), ring_buffer.data() + hop_length, overlap * sizeof(float));

    // 2. TỐI ƯU CỰC ĐOAN: Loop Fusion - Tính Preemphasis và ghi thẳng vào Ring Buffer
    float* RESTRICT p_tail = ring_buffer.data() + overlap;
    const float* RESTRICT p_raw = raw_audio_data;
    
    // Áp dụng hệ số 0.90f như thiết kế ban đầu của bạn
    p_tail[0] = p_raw[0] - 0.90f * prev_sample;
    for (size_t i = 1; i < hop_length; ++i) {
        p_tail[i] = p_raw[i] - 0.90f * p_raw[i - 1];
    }
    prev_sample = p_raw[hop_length - 1];

    // Cập nhật số mẫu đã nạp vào hệ thống
    samples_ingested += hop_length;

    // 3. WARM-UP CHECK (No-Padding Logic)
    // Nếu chưa hút đủ n_fft (800 mẫu), hệ thống từ chối tính toán và nhả về nullptr
    if (samples_ingested < n_fft) {
        return nullptr; 
    }

    // 4. Chạy luồng DSP
    compute_power_spectrum();
    compute_log_mel_energies();
    compute_dct();
    
    return &mfccs_buf;
}