#pragma once
#include <cstdint>
#include <cmath>

namespace Config {
	struct Audio;
	// ==========================================
    // 1. MODULE MFCC FEATURE EXTRACTION
    // ==========================================
    struct MFCC {
		static constexpr uint32_t SAMPLE_RATE = 16000;
        static constexpr uint16_t FRAME_LENGTH_MS = 50;
        static constexpr float HOP_PERCENT = 0.5f;
        
        static constexpr uint16_t N_FFT = static_cast<uint16_t>(SAMPLE_RATE * 1e-3f * FRAME_LENGTH_MS);
        static constexpr uint16_t TARGET_HOP = static_cast<uint16_t>(N_FFT * HOP_PERCENT);
        
        static constexpr uint8_t N_MELS = 40;
        static constexpr uint8_t N_MFCC = 16;
        static constexpr uint8_t TARGET_WIDTH = 41;

		static constexpr float PREEMPHASIS_COEFF = 0.90f;
    };

    // ==========================================
    // 2. MODULE NOISE REDUCTION (DSP Filters)
    // ==========================================
    struct NoiseReduction {
        static constexpr float BPF_LOWCUT_FREQ = 250.0f;
        static constexpr float BPF_HIGHCUT_FREQ = 5000.0f;
        static constexpr float ZCR_MIN_THRESHOLD = 0.07f;
    };

    // ==========================================
    // 3. MODULE AUTO GAIN CONTROL (AGC)
    // ==========================================
    struct AGC {
        static constexpr float TARGET_RMS = 0.05f;
        static constexpr float MAX_GAIN = 10.0f;
        static constexpr float MIN_GAIN = 0.1f;
        static constexpr float ATTACK_TIME = 0.01f;
        static constexpr float RELEASE_TIME = 0.5f;
        
		static inline const float ALPHA_ATTACK = static_cast<float>(
			std::exp(-1.0 / (MFCC::SAMPLE_RATE * ATTACK_TIME))
		);

        static inline const float ALPHA_RELEASE = static_cast<float>(
			std::exp(-1.0 / (MFCC::SAMPLE_RATE * RELEASE_TIME))
		);
    };

	// ==========================================
    // 4. MODULE AUDIO CAPTURE
    // ==========================================
    struct Audio {
        static constexpr uint32_t HW_SAMPLE_RATE = 16000;
        static constexpr float FRAME_LENGTH_SEC = 1.0f;
        static constexpr float OVERLAP_SEC = 0.5f;
        
        static constexpr uint32_t CHUNK_SAMPLES = static_cast<uint32_t>(OVERLAP_SEC * HW_SAMPLE_RATE);
        static constexpr uint8_t DOWNSAMPLE_FACTOR = HW_SAMPLE_RATE / MFCC::SAMPLE_RATE;
		static constexpr uint32_t HW_PROCESS_CHUNK = MFCC::TARGET_HOP * DOWNSAMPLE_FACTOR;
        
        static constexpr uint32_t SLIDING_BUFFER_CAPACITY = HW_SAMPLE_RATE * 3; 
        static constexpr uint16_t LOCKFREE_BUFFER_SIZE = 200;
        static constexpr uint16_t FETCH_TIMEOUT_MS = 5000; 
    };
	
    // ==========================================
    // 5. MODULE AI INFERENCE
    // ==========================================
    struct AI {
		static constexpr uint8_t INFERENCE_HOP_FRAMES = 20;
        static constexpr uint8_t WARMUP_RUNS = 5;
        static constexpr uint8_t INFERENCE_QUEUE_SIZE = 10;  // Increased from 10 for I/O buffering spikes
		static constexpr uint32_t TENSOR_SIZE = MFCC::N_MFCC * MFCC::TARGET_WIDTH;
    };

	// ==========================================
    // 6. MODULE OUTPUT & ALERTING
    // ==========================================
	struct Output {
		static constexpr float ALPHA_SMOOTH = 0.5f;
		static constexpr float THRESHOLD_TRIGGER = 0.52f;
		static constexpr float THRESHOLD_RELEASE = 0.3f;
		static constexpr float RAW_PROB_THRESHOLD = 0.52f;

		static constexpr uint32_t TIME_WINDOW_SEC = 4; 
		static constexpr uint8_t MIN_FRAMES_ALERT = 3; 
	};

    // ==========================================
    // 7. MODULE THREAD SCHEDULING (Real-time)
    // ==========================================
    struct Threading {
        static constexpr uint8_t CORE_AI = 1;
        static constexpr uint8_t CORE_WATCHDOG = 3;
        static constexpr uint8_t PRIO_AI = 0;         
        static constexpr uint8_t PRIO_WATCHDOG = 50;  
        static constexpr uint8_t AI_THREADS = 1;
    };

    // ==========================================
    // 8. MODULE SYSTEM LOGGING / PATHS
    // ==========================================
    struct System {
        static constexpr const char* INFERENCE_LOG_PATH = "inference_logs";
        static constexpr const char* SYSTEM_LOG_PATH = "system_logs";
        
        static constexpr uint8_t OUTPUT_QUEUE_SIZE = 20;  // Increased from 20 for I/O buffering spikes
        static constexpr uint8_t WATCHDOG_SLEEP_SEC = 2;
        static constexpr uint16_t QUEUE_POP_TIMEOUT_MS = 100;
        static constexpr uint8_t LOG_HEARTBEAT_INTERVAL = 15;
    };
}