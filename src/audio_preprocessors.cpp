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

inline uint32_t getSignBit(float f) {
    uint32_t i;
    std::memcpy(&i, &f, sizeof(float));
    return i >> 31;
}

// ==============================

AutoGainControlProcessor::AutoGainControlProcessor() {
    alpha_attack = Config::GetAlphaAttack();
    alpha_release = Config::GetAlphaRelease();
}

void AutoGainControlProcessor::process(std::vector<float>& audio_chunk) {
    double sum_sq = 0.0;
	size_t size = audio_chunk.size();
	size_t i = 0;

	#ifdef __ARM_NEON
	// Khởi tạo thanh ghi vector chứa 4 số 0.0f để cộng dồn
    float32x4_t v_sum = vdupq_n_f32(0.0f);
    
    // Xử lý 4 phần tử cùng lúc
    for (; i + 3 < size; i += 4) {
        // Tải 4 mẫu âm thanh từ mảng vào thanh ghi NEON
        float32x4_t v_val = vld1q_f32(&audio_chunk[i]);
        
        // Lệnh vmlaq_f32 (Vector Multiply-Accumulate) thực hiện nhân và cộng trong 1 bước
        v_sum = vmlaq_f32(v_sum, v_val, v_val); 
    }

	// 5. Cộng ngang (Horizontal Add) 4 phần tử cuối cùng
	#if defined(__aarch64__)
		sum_sq += vaddvq_f32(v_sum); 
	#else
		float temp[4];
		vst1q_f32(temp, v_sum1);
		sum_sq += temp[0] + temp[1] + temp[2] + temp[3];
	#endif
	#endif

    // Xử lý các phần tử lẻ còn sót lại ở cuối mảng (nếu size không chia hết cho 4)
    for (; i < size; ++i) {
        sum_sq += audio_chunk[i] * audio_chunk[i];
    }

    double current_rms = std::sqrt(sum_sq / size);
    if (current_rms < 1e-6) current_rms = 1e-6;

    if (current_rms > smoothed_rms) {
        smoothed_rms = alpha_attack * smoothed_rms + (1 - alpha_attack) * current_rms;
    } else {
        smoothed_rms = alpha_release * smoothed_rms + (1 - alpha_release) * current_rms;
    }

    double desired_gain = Config::TARGET_RMS / smoothed_rms;
    current_gain = std::clamp(desired_gain, Config::MIN_GAIN, Config::MAX_GAIN);
    i = 0;

    #ifdef __ARM_NEON // NEON-optimized version
    // Load hằng số current_gain vào thanh ghi vector (chứa 4 giá trị current_gain giống nhau)
    float32x4_t v_gain = vdupq_n_f32(static_cast<float>(current_gain));
    
    // Giới hạn [-1.0, 1.0] cho lệnh clamp
    float32x4_t v_min = vdupq_n_f32(-1.0f);
    float32x4_t v_max = vdupq_n_f32(1.0f);

    // Xử lý 4 samples cùng một lúc
    for (; i + 3 < size; i += 4) {
        // Load 4 giá trị float từ mảng vào thanh ghi NEON
        float32x4_t v_samples = vld1q_f32(&audio_chunk[i]);
        
        // Nhân 4 samples với gain: v_out = v_samples * v_gain
        float32x4_t v_out = vmulq_f32(v_samples, v_gain);
        
        // Clamp giá trị trong khoảng [-1.0, 1.0]
        v_out = vmaxq_f32(v_min, vminq_f32(v_out, v_max));
        
        // Lưu 4 giá trị đã xử lý ngược lại vào mảng
        vst1q_f32(&audio_chunk[i], v_out);
    }
    // Xử lý nốt các phần tử lẻ còn sót lại (nếu kích thước chunk không chia hết cho 4)
    #endif

    for (; i < size; ++i) {
        audio_chunk[i] = std::clamp(static_cast<float>(audio_chunk[i] * current_gain), -1.0f, 1.0f);
    }
}

void ZCRGateProcessor::process(std::vector<float>& audio_chunk) {
    if (audio_chunk.empty()) return;

    // Bước 1: Tính ZCR
    double zcr = calculateZCR(audio_chunk);

    // Bước 2: Dựa vào ZCR, áp dụng Gate & Smoothing
    applyEnvelopeSmoothing(audio_chunk, zcr);
}

ZCRGateProcessor::ZCRGateProcessor(float threshold, float alpha_fade) 
    : threshold(threshold), alpha_fade(alpha_fade) {}

double ZCRGateProcessor::calculateZCR(const std::vector<float>& audio_chunk) {
    size_t audio_chunk_size = audio_chunk.size();
    if (audio_chunk_size == 0) return 0.0;

    uint32_t zero_crossings = 0;

    // 1. Xử lý phần tử đầu tiên (Khớp nối với chunk trước đó)
    // Ép kiểu con trỏ float thành uint32_t để dịch bit (Không tốn chu kỳ CPU)
    uint32_t sign_prev = getSignBit(last_sample);
    uint32_t sign_curr = getSignBit(audio_chunk[0]);
    zero_crossings += (sign_prev ^ sign_curr);
    
    size_t i = 1;

    // 2. VÒNG LẶP NÓNG NEON: Xử lý 4 phần tử cùng lúc (Vectorized Branchless)
    #ifdef __ARM_NEON
    // NEON-optimized version
    // Khởi tạo vector đếm bằng 0
    uint32x4_t v_zc_count = vdupq_n_u32(0); 

    for (; i + 3 < audio_chunk_size; i += 4) {
        // Tải 4 mẫu trước đó (Unaligned load từ i-1) và 4 mẫu hiện tại (từ i)
        float32x4_t v_prev = vld1q_f32(&audio_chunk[i - 1]);
        float32x4_t v_curr = vld1q_f32(&audio_chunk[i]);

        // "Đánh lừa" trình biên dịch: Ép kiểu float vector thành uint32 vector 
        // Lệnh này hoàn toàn MIỄN PHÍ về mặt chu kỳ (zero-cost)
        uint32x4_t u_prev = vreinterpretq_u32_f32(v_prev);
        uint32x4_t u_curr = vreinterpretq_u32_f32(v_curr);

        // Dịch phải 31 bit để cô lập Bit Dấu
        u_prev = vshrq_n_u32(u_prev, 31);
        u_curr = vshrq_n_u32(u_curr, 31);

        // XOR 4 cặp bit dấu cùng lúc (1 = giao cắt, 0 = không giao cắt)
        uint32x4_t v_xor = veorq_u32(u_prev, u_curr);

        // Cộng dồn 4 kết quả vào vector đếm
        v_zc_count = vaddq_u32(v_zc_count, v_xor);
    }

    // Gộp 4 kết quả đếm từ vector NEON vào biến scalar
    zero_crossings += vgetq_lane_u32(v_zc_count, 0) + vgetq_lane_u32(v_zc_count, 1) +
                      vgetq_lane_u32(v_zc_count, 2) + vgetq_lane_u32(v_zc_count, 3);
                      
    #endif
    // 3. Xử lý các phần tử lẻ còn sót lại ở cuối chunk
    for (; i < audio_chunk_size; ++i) {
        uint32_t s_prev = getSignBit(audio_chunk[i - 1]);
        uint32_t s_curr = getSignBit(audio_chunk[i]);
        zero_crossings += (s_prev ^ s_curr);
    }

    // 4. Lưu lại mẫu cuối cùng cho lần gọi hàm tiếp theo
    last_sample = audio_chunk.back();

    // --- Tính ZCR Rate ---
    return static_cast<double>(zero_crossings) / audio_chunk_size;
}

void ZCRGateProcessor::applyEnvelopeSmoothing(std::vector<float>& audio_chunk, double zcr) {
    // (Lưu ý: Đoạn Loop tính current_gain và nhân vào processed cũng có thể dùng NEON
    // như đã thảo luận ở phần AGC để tối ưu triệt để)
    float target_gain = (zcr < threshold) ? 0.01f : 1.0f;
    float constant = (1.0f - alpha_fade) * target_gain;

    size_t processed_size = audio_chunk.size();
    size_t i = 0;
    
    #ifdef __ARM_NEON
    // NEON-optimized version for applying gain with envelope smoothing
    /*
    ============== FORMULA ===================
    current_gain = (alpha_fade * current_gain) + constant;
    Trong đó: C = (1 - alpha_fade) * target_gain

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

    // 1. TÍNH TOÁN TRƯỚC VECTƠ HẰNG SỐ (Bên ngoài vòng lặp nóng)
    // Tối ưu hóa Vector v_A: Chỉ cần 2 phép nhân
    float alpha2 = alpha_fade * alpha_fade;
    float alpha3 = alpha2 * alpha_fade;
    float alpha4 = alpha2 * alpha2;
    float32x4_t v_A = { alpha_fade, alpha2, alpha3, alpha4 };

    // Tối ưu hóa Vector v_K: Sử dụng tính chất đệ quy (Chỉ cần 3 nhân, 3 cộng)
    float k0 = constant;
    float k1 = alpha_fade * k0 + constant;
    float k2 = alpha_fade * k1 + constant;
    float k3 = alpha_fade * k2 + constant;
    float32x4_t v_K = { k0, k1, k2, k3 };

    // 2. VÒNG LẶP NÓNG BẰNG NEON
    for (; i + 3 < processed_size; i += 4) {
        // Tải 4 mẫu âm thanh từ RAM
        float32x4_t v_audio = vld1q_f32(&audio_chunk[i]);

        // Tính 4 mức Gain cùng TỨC THÌ: v_gain = v_A * current_gain + v_K
        // vdupq_n_f32 nhân bản current_gain ra 4 ô của vector
        float32x4_t v_gain = vmlaq_f32(v_K, v_A, vdupq_n_f32(current_gain));

        // Áp dụng Gain vào âm thanh: v_audio = v_audio * v_gain
        v_audio = vmulq_f32(v_audio, v_gain);

        // Lưu âm thanh đã xử lý lại vào RAM
        vst1q_f32(&audio_chunk[i], v_audio);

        // Cập nhật current_gain cho chu kỳ 4 mẫu tiếp theo
        // Rút phần tử cuối cùng (g3) ra khỏi thanh ghi vector
        current_gain = vgetq_lane_f32(v_gain, 3);
    }
    #endif

    // 3. Xử lý phần tử lẻ ở cuối mảng bằng C++ thuần
    for (; i < processed_size; ++i) {
        current_gain = (alpha_fade * current_gain) + constant;
        audio_chunk[i] *= current_gain;
    }

    // return processed;
}

BandPassFilterProcessor::BandPassFilterProcessor() {
    // Note: To perfectly match scipy.signal.butter in C++, you would implement a Biquad cascade here.
    // For brevity, this represents the stub where DSP filtering logic goes.

    // Stage 1
    biquads.emplace_back(
        0.3847785020098294f, 0.7695570040196588f, 0.3847785020098294f,
        0.4341432681095866f, 0.221423072908745f
    );

    // Stage 2
    biquads.emplace_back(
        1.0f, -2.0f, 1.0f,
        -1.861355589430424f, 0.870949868824316f
    );
}

void BandPassFilterProcessor::process(std::vector<float>& audio_chunk) {
    // Basic pass-through implementation (Requires DSP library like DSPFilters for true IIR)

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