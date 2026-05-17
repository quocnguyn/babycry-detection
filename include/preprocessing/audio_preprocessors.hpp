// --- audio_processors.h ---
#pragma once
#include <vector>
#include <memory>
#include "filters/biquad.hpp"

class AudioProcessor {
public:
    virtual ~AudioProcessor() = default;
    virtual void process(std::vector<float>& audio_chunk) = 0;
};

class AutoGainControlProcessor : public AudioProcessor {
private:
    double current_gain = 1.0;
    double smoothed_rms = 0.0;
    double alpha_attack;
    double alpha_release;
public:
    AutoGainControlProcessor();
    void process(std::vector<float>& audio_chunk) override;
};

// --- UPDATED: BandPassProcessor ---
class BandPassFilterProcessor : public AudioProcessor {
private:
    std::vector<BiquadFilter> biquads; // Cascade of biquads for the bandpass filter

public:
    BandPassFilterProcessor();
    void process(std::vector<float>& audio_chunk) override;
};


class ZCRGateProcessor : public AudioProcessor {
private:
    float threshold;
    float alpha_fade;
    float current_gain = 1.0f;
    float last_sample = 0.0f;

    // --- CÁC HÀM HELPER MỚI ---
    // Hàm 1: Tính toán tỷ lệ giao cắt điểm 0
    double calculateZCR(const std::vector<float>& audio_chunk);

    // Hàm 2: Áp dụng độ lợi có làm mượt
    void applyEnvelopeSmoothing(std::vector<float>& audio_chunk, double zcr);

public:
    ZCRGateProcessor(float threshold = 0.05f, float alpha_fade = 0.985f);
    void process(std::vector<float>& audio_chunk) override;
};

class AudioPipelineProcessor : public AudioProcessor {
private:
    std::vector<std::shared_ptr<AudioProcessor>> processors;
public:
    AudioPipelineProcessor(std::vector<std::shared_ptr<AudioProcessor>> procs);
    void process(std::vector<float>& audio_chunk) override;
};