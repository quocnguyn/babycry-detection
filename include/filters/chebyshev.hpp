#include "biquad.hpp"
#include <iostream>
#include <vector>

// 4th-Order Chebyshev Low-Pass Filter
class ChebyshevDecimator {
private:
    std::vector<BiquadFilter> biquads;
    int decimation_factor;

public:
    ChebyshevDecimator(int factor) : decimation_factor(factor) {
        // Coefficients generated via SciPy for:
        // Fs = 48000 Hz, Fc = 8000 Hz, Ripple = 0.5 dB, Order = 4
        // scipy.signal.cheby1(4, 0.5, 8000, fs=48000, btype='low', output='sos')
        
        // Stage 1 (Biquad 1)
        biquads.emplace_back(
            0.01588483f, 0.03176966f, 0.01588483f, // b0, b1, b2
           -1.09626410f, 0.39186349f               // a1, a2
        );

        // Stage 2 (Biquad 2)
        biquads.emplace_back(
            1.0f, 2.0f, 1.0f,                      // b0, b1, b2 (Gain applied globally via b0 of stage 1)
           -0.82915785f, 0.73990746f               // a1, a2
        );
    }

    std::vector<float> process(const std::vector<float>& input) {
        std::vector<float> output;
        output.reserve(input.size() / decimation_factor + 1);

        for (size_t i = 0; i < input.size(); ++i) {
            // Pass the sample through the cascade of biquads
            float sample = input[i];
            for (auto& biquad : biquads) {
                sample = biquad.process(sample);
            }

            // Decimate: Only keep every Nth sample
            if (i % decimation_factor == 0) {
                output.push_back(sample);
            }
        }

        return output;
    }
};