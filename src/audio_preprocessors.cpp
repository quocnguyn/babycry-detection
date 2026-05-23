// --- audio_preprocessors.cpp ---
#include "preprocessing/audio_preprocessors.hpp"
#include "config.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <algorithm>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

// ====== HELPER FUNCTIONS ======

namespace {
	inline uint32_t getSignBit(float f) {
		uint32_t i;
		std::memcpy(&i, &f, sizeof(float));
		return i >> 31;
	}

	inline void calculate_smoothed_rms(float &previous_rms, const float &current_rms, const float &alpha) {
		previous_rms = alpha * (previous_rms - current_rms) + current_rms;
	}

	inline float sum_of_squares(const float* data, size_t size) {
        float sum = 0.0f;
        size_t i = 0;
#ifdef __ARM_NEON
		// Khởi tạo thanh ghi vector chứa 4 số 0.0f để cộng dồn
        float32x4_t v_sum = vdupq_n_f32(0.0f);
        for (; i + 3 < size; i += 4) {
			// Tải 4 mẫu âm thanh từ mảng vào thanh ghi NEON
            float32x4_t v_val = vld1q_f32(&data[i]);
			// Lệnh vmlaq_f32 (Vector Multiply-Accumulate) thực hiện nhân và cộng trong 1 bước
            v_sum = vmlaq_f32(v_sum, v_val, v_val);
        }
	
		// 5. Cộng ngang (Horizontal Add) 4 phần tử cuối cùng
    #if defined(__aarch64__)
        sum += vaddvq_f32(v_sum); 
    #else
		float32x2_t pair = vpadd_f32(vget_low_f32(v_sum), vget_high_f32(v_sum));
		sum += vget_lane_f32(pair, 0) + vget_lane_f32(pair, 1);
    #endif
#endif
		// Xử lý các phần tử lẻ còn sót lại ở cuối mảng (nếu size không chia hết cho 4)
        for (; i < size; ++i) { sum += data[i] * data[i]; }
        return sum;
    }

	inline void apply_gain_and_clamp(float* data, size_t size, float gain) {
        size_t i = 0;
#ifdef __ARM_NEON
		// Load hằng số current_gain vào thanh ghi vector (chứa 4 giá trị current_gain giống nhau)
        float32x4_t v_gain = vdupq_n_f32(gain);

		// Giới hạn [-1.0, 1.0] cho lệnh clamp
        float32x4_t v_min = vdupq_n_f32(-1.0f);
        float32x4_t v_max = vdupq_n_f32(1.0f);
        for (; i + 3 < size; i += 4) {
            float32x4_t v_samples = vld1q_f32(&data[i]);
			// Nhân 4 samples với gain: v_out = v_samples * v_gain
            float32x4_t v_out = vmulq_f32(v_samples, v_gain);
            v_out = vmaxq_f32(v_min, vminq_f32(v_out, v_max)); // Clamp giá trị trong khoảng [-1.0, 1.0]
            vst1q_f32(&data[i], v_out);
        }
#endif
		// Xử lý nốt các phần tử lẻ còn sót lại (nếu kích thước chunk không chia hết cho 4)
        for (; i < size; ++i) { data[i] = std::clamp<float>(data[i] * gain, -1.0f, 1.0f); }
    }

	inline double calculate_zcr(const float* data, size_t size, float last_sample) {
        if (size == 0) return 0.0;
        
        uint32_t zero_crossings = 0;
		// Ép kiểu con trỏ float thành uint32_t để dịch bit
		uint32_t sign_prev = getSignBit(last_sample);
		uint32_t sign_curr = getSignBit(data[0]);

		// So sánh để kiểm tra giao cắt điểm 0 tại trục hoành
		zero_crossings += (sign_prev ^ sign_curr);
        
        size_t i = 1;

#ifdef __ARM_NEON
		// Khởi tạo zero crossing count vector cho 4 phần tử cùng lúc
        uint32x4_t v_zc_count = vdupq_n_u32(0);

        for (; i + 3 < size; i += 4) {
			// Khởi tạo 2 vector chứa 4 mẫu âm thanh lệch nhau 1 vị trí
			float32x4_t v_prev = vld1q_f32(&data[i - 1]); // v_prev = {x[i-1], x[i], x[i+1], x[i+2]} 
			float32x4_t v_curr = vld1q_f32(&data[i]); // v_curr = {x[i], x[i+1], x[i+2], x[i+3]}

			// Ép kiểu float vector thành uint32 vector (lệnh zero-cost)
			uint32x4_t u_prev = vreinterpretq_u32_f32(v_prev);
			uint32x4_t u_curr = vreinterpretq_u32_f32(v_curr);

			// ====== Dịch bit và so sánh bằng SIMD ======
			u_prev = vshrq_n_u32(u_prev, 31);
			u_curr = vshrq_n_u32(u_curr, 31);

            uint32x4_t v_xor = veorq_u32(u_prev, u_curr);
			// ===========================================

            v_zc_count = vaddq_u32(v_zc_count, v_xor);
        }

		#if defined(__aarch64__)
			// AArch64: Direct reduction
			zero_crossings += vaddvq_u32(v_zc_count);
		#else
			// 32-bit ARM: Pairwise reduction as fallback
			uint32x2_t pair = vpadd_u32(vget_low_u32(v_zc_count), vget_high_u32(v_zc_count));
			zero_crossings += vget_lane_u32(pair, 0) + vget_lane_u32(pair, 1);
		#endif
#endif
        for (; i < size; ++i) {
            uint32_t s_prev = getSignBit(data[i - 1]);
            uint32_t s_curr = getSignBit(data[i]);
            zero_crossings += (s_prev ^ s_curr);
        }
        return static_cast<double>(zero_crossings) / size;
    }

	/*
    ============== FORMULA ENVELOPE SMOOTHING ===================
    current_gain = (alpha_fade * current_gain) + constant;
    Trong đó: constant = (1 - alpha_fade) * target_gain

    g_pre = current_gain (trước khi cập nhật)

    g0 = (alpha_fade * g_pre) + constant

    g1 = (alpha_fade * g0) + constant
       = (alpha_fade^2 * g_pre) + (alpha_fade * constant) + constant
    
    g2 = (alpha_fade * g1) + constant
       = (alpha_fade^3 * g_pre) + (alpha_fade^2 * constant) +
         (alpha_fade * constant) + constant

    g3 = (alpha_fade * g2) + constant
       = (alpha_fade^4 * g_pre) + (alpha_fade^3 * constant) +
         (alpha_fade^2 * constant) + (alpha_fade * constant) + constant
    */

	inline void apply_envelope_smoothing(float* data, size_t size, float& current_gain, float alpha_fade, float constant) {
        size_t i = 0;
        
#ifdef __ARM_NEON
        float alpha2 = alpha_fade * alpha_fade;
        float alpha3 = alpha2 * alpha_fade;
        float alpha4 = alpha2 * alpha2;
        float32x4_t v_A = { alpha_fade, alpha2, alpha3, alpha4 };

        float k0 = constant;
        float k1 = alpha_fade * k0 + constant;
        float k2 = alpha_fade * k1 + constant;
        float k3 = alpha_fade * k2 + constant;
        float32x4_t v_K = { k0, k1, k2, k3 };

        for (; i + 3 < size; i += 4) {
            float32x4_t v_audio = vld1q_f32(&data[i]);
			// Tính 4 mức Gain cùng lúc: v_gain = v_A * current_gain + v_K
			// vdupq_n_f32: Tạo vector chứa 4 giá trị current_gain giống nhau
            float32x4_t v_gain = vmlaq_f32(v_K, v_A, vdupq_n_f32(current_gain));
            
			// v_audio = v_audio * v_gain
            v_audio = vmulq_f32(v_audio, v_gain);
            vst1q_f32(&data[i], v_audio);
            
			// Lưu lại current_gain cho 4 mẫu tiếp theo (lấy phần tử cuối cùng g3)
            current_gain = vgetq_lane_f32(v_gain, 3);
        }
#endif
        for (; i < size; ++i) {
            current_gain = (alpha_fade * current_gain) + constant;
            data[i] *= current_gain;
        }
    }
}
// ==============================

AutoGainControlProcessor::AutoGainControlProcessor()
 : alpha_attack(Config::AGC::ALPHA_ATTACK), alpha_release(Config::AGC::ALPHA_RELEASE) {}

void AutoGainControlProcessor::process(std::vector<float>& audio_chunk) {
    size_t size = audio_chunk.size();
    float sum_sq = sum_of_squares(audio_chunk.data(), size);

    float current_rms = sqrtf(sum_sq / size);
    if (current_rms < 1e-6f) current_rms = 1e-6f;

	calculate_smoothed_rms(smoothed_rms, current_rms, (current_rms > smoothed_rms) ? alpha_attack : alpha_release);

    float desired_gain = Config::AGC::TARGET_RMS / smoothed_rms;
    current_gain = std::clamp<float>(desired_gain, Config::AGC::MIN_GAIN, Config::AGC::MAX_GAIN);
	apply_gain_and_clamp(audio_chunk.data(), size, static_cast<float>(current_gain));
}

void ZCRGateProcessor::process(std::vector<float>& audio_chunk) {
    if (audio_chunk.empty()) return;

	size_t audio_chunk_size = audio_chunk.size();

    // Bước 1: Tính ZCR
    double zcr = calculate_zcr(audio_chunk.data(), audio_chunk_size, last_sample);
	last_sample = audio_chunk.back();

    // Bước 2: Dựa vào ZCR, áp dụng Gate & Smoothing
	float target_gain = (zcr < threshold) ? 0.01f : 1.0f;
    float constant = (1.0f - alpha_fade) * target_gain;

    apply_envelope_smoothing(audio_chunk.data(), audio_chunk.size(), current_gain, alpha_fade, constant);
}

ZCRGateProcessor::ZCRGateProcessor(float threshold, float alpha_fade) 
    : threshold(threshold), alpha_fade(alpha_fade) {}

BandPassFilterProcessor::BandPassFilterProcessor() {
    // Stage 1
    biquads.emplace_back(
        0.3847785020098294, 0.7695570040196588, 0.3847785020098294,
        0.4341432681095866, 0.221423072908745
    );

    // Stage 2
    biquads.emplace_back(
        1.0, -2.0, 1.0,
        -1.861355589430424, 0.870949868824316
    );
}

void BandPassFilterProcessor::process(std::vector<float>& audio_chunk) {
    for (float& sample : audio_chunk) {
        // Tín hiệu đi qua stage 1
        for (auto& biquad : biquads) {
            sample = biquad.process(sample);
        }
    }
}

AudioPipelineProcessor::AudioPipelineProcessor(std::vector<std::shared_ptr<AudioProcessor>> procs) : processors(procs) {}

void AudioPipelineProcessor::process(std::vector<float>& audio_chunk) {
    for (auto& proc : processors) {
        proc->process(audio_chunk);
    }
}