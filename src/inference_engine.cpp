#include "inference_engine.hpp"
#include <iostream>
#include <cmath>
#include <algorithm>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

namespace {
    inline void quantize_to_int8(const float* features, int8_t* input_data, size_t size, float inv_scale, int32_t zero_point) {
    	size_t i = 0;
#ifdef __ARM_NEON
		// Khởi tạo các thanh ghi vector chứa hằng số scale và zero_point
		float32x4_t v_scale = vdupq_n_f32(inv_scale);
		float32x4_t v_zp = vdupq_n_f32(static_cast<float>(zero_point));

		// Xử lý 4 đặc trưng (features) cùng một lúc
		for (; i + 3 < size; i += 4) {
			float32x4_t v_feat = vld1q_f32(&features[i]); // Tải 4 số float từ mảng features
			float32x4_t v_quant = vmlaq_f32(v_zp, v_feat, v_scale); // (features[i] * scale) + zero_point (Fused Multiply-Add)
			int32x4_t v_int32 = vcvtaq_s32_f32(v_quant); // Ép kiểu float sang int32, tự động làm tròn
			// Cắt (saturating narrow) từ int32 xuống int16
			int16x4_t v_int16 = vqmovn_s32(v_int32);
			// Cắt tiếp từ int16 xuống int8_t (Nó sẽ tự động kẹp giá trị ở mức -128 đến 127 thay cho std::clamp)
			int8x8_t v_int8 = vqmovn_s16(vcombine_s16(v_int16, v_int16));
			
			// Ép 4 byte (int8) vào input_data của TFLite
			vst1_lane_u32(reinterpret_cast<uint32_t*>(&input_data[i]), vreinterpret_u32_s8(v_int8), 0);
		}
#endif

		// Xử lý các phần tử lẻ còn lại ở cuối mảng nếu không chia hết cho 4
		for (; i < size; ++i) {
			float raw_quantized = std::round(features[i] * inv_scale) + zero_point;
			input_data[i] = static_cast<int8_t>(std::clamp<int>(static_cast<int>(raw_quantized), -128, 127));
		}
    }
}

InferenceEngine::InferenceEngine(const std::string& model_path,
    const EngineConfig& config, std::shared_ptr<ILogger> logger) 
    : logger_(std::move(logger)) {

    model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
    if (!model) {
        char errbuf[256];
        snprintf(errbuf, sizeof(errbuf), "[InferenceEngine] Failed to load model from %s", model_path.c_str());
        logger_->error(errbuf);
        return;
    }

    if (tflite::InterpreterBuilder(*model, resolver)(&interpreter) != kTfLiteOk) {
        logger_->error("[InferenceEngine] Failed to build TFLite interpreter.");
        return;
    }

    TfLiteXNNPackDelegateOptions xnnpack_options = TfLiteXNNPackDelegateOptionsDefault();
    xnnpack_options.num_threads = config.num_threads; // Lấy từ config
    xnnpack_delegate = TfLiteXNNPackDelegateCreate(&xnnpack_options);

    if (interpreter->ModifyGraphWithDelegate(xnnpack_delegate) != kTfLiteOk) {
        logger_->warn("[InferenceEngine] Warning: XNNPACK delegate not applied, using CPU fallback.");
    }

    if (interpreter->AllocateTensors() != kTfLiteOk) {
        logger_->error("[InferenceEngine] Failed to allocate tensors.");
        return; // Bắt buộc dừng tại đây
    }

    // --- PRE-COMPUTE TENSORS METADATA ---
    TfLiteTensor* input_tensor = interpreter->tensor(interpreter->inputs()[0]);
    
    // Validate đúng kiểu dữ liệu INT8
    if (input_tensor->type != kTfLiteInt8) {
        logger_->error("[InferenceEngine] Unsupported input type. Only INT8 is supported.");
        return;
    }

    // Đếm chính xác số elements thay vì đếm bytes
    cached_input_elements = 1;
    for (int d = 0; d < input_tensor->dims->size; ++d) {
        cached_input_elements *= input_tensor->dims->data[d];
    }

    cached_input_inv_scale = 1.0f / input_tensor->params.scale;
    cached_input_zero_point = input_tensor->params.zero_point;

    int num_output_tensors = interpreter->outputs().size();
    cached_output_configs.reserve(num_output_tensors);
    cached_results.resize(num_output_tensors); 

    for (int i = 0; i < num_output_tensors; ++i) {
        TfLiteTensor* output_tensor = interpreter->tensor(interpreter->outputs()[i]);
        
        if (output_tensor->type != kTfLiteInt8) {
            char errbuf[256];
            snprintf(errbuf, sizeof(errbuf), "[InferenceEngine] Unsupported output type at task %u", i);
            logger_->error(errbuf);
            return;
        }

        TaskConfig task_cfg;
        task_cfg.scale = output_tensor->params.scale;
        task_cfg.zero_point = output_tensor->params.zero_point;
        task_cfg.num_classes = output_tensor->dims->data[output_tensor->dims->size - 1];
        task_cfg.is_binary = (task_cfg.num_classes == 1);
        
        int actual_classes = task_cfg.is_binary ? 2 : task_cfg.num_classes;
        cached_results[i].resize(actual_classes); 

        cached_output_configs.push_back(task_cfg);
    }

    ready = true;
    char infobuf[512];
    snprintf(infobuf, sizeof(infobuf),
             "[InferenceEngine] Ready: %s | Threads: %u | Input Size: %zu",
             model_path.c_str(), config.num_threads, cached_input_elements);
    logger_->info(infobuf);
}

InferenceEngine::~InferenceEngine() {
    if (xnnpack_delegate != nullptr) {
        TfLiteXNNPackDelegateDelete(xnnpack_delegate);
    }
}

// Move Constructor
InferenceEngine::InferenceEngine(InferenceEngine&& other) noexcept 
    : model(std::move(other.model)),
      resolver(std::move(other.resolver)),
      interpreter(std::move(other.interpreter)),
      xnnpack_delegate(other.xnnpack_delegate),
      ready(other.ready),
      cached_input_elements(other.cached_input_elements),
      cached_input_inv_scale(other.cached_input_inv_scale),
      cached_input_zero_point(other.cached_input_zero_point),
      cached_output_configs(std::move(other.cached_output_configs)),
      logger_(std::move(other.logger_)),
	  cached_results(std::move(other.cached_results)) {
    // Ngắt kết nối delegate ở object cũ để tránh double-free
    other.xnnpack_delegate = nullptr;
    other.ready = false;
}

// Move Assignment
InferenceEngine& InferenceEngine::operator=(InferenceEngine&& other) noexcept {
    if (this != &other) {
        if (xnnpack_delegate != nullptr) {
            TfLiteXNNPackDelegateDelete(xnnpack_delegate);
        }
        model = std::move(other.model);
        resolver = std::move(other.resolver);
        interpreter = std::move(other.interpreter);
        xnnpack_delegate = other.xnnpack_delegate;
        ready = other.ready;
        cached_input_elements = other.cached_input_elements;
        cached_input_inv_scale = other.cached_input_inv_scale;
        cached_input_zero_point = other.cached_input_zero_point;
        cached_output_configs = std::move(other.cached_output_configs);
        cached_results = std::move(other.cached_results);
        logger_ = std::move(other.logger_);
        other.xnnpack_delegate = nullptr;
        other.ready = false;
    }
    return *this;
}

const std::vector<std::vector<float>>* InferenceEngine::predict(const std::vector<float>& features) {
    if (!ready) {
        logger_->error("[InferenceEngine] Error: Engine is not ready.");
        return nullptr;
    }
    
    if (features.size() != cached_input_elements) {
        logger_->error("[InferenceEngine] Input size mismatch: expected " + std::to_string(cached_input_elements) + ", got " + std::to_string(features.size()));
        return nullptr;
    }

    int8_t* input_data = interpreter->typed_input_tensor<int8_t>(0);
	size_t size = features.size();
	quantize_to_int8(features.data(), input_data, size, cached_input_inv_scale, cached_input_zero_point);

    if (interpreter->Invoke() != kTfLiteOk) {
        logger_->error("[InferenceEngine] Failed to invoke interpreter.");
    }

    for (size_t task_idx = 0; task_idx < cached_output_configs.size(); ++task_idx) {
        int8_t* output_data = interpreter->typed_output_tensor<int8_t>(task_idx);
        const auto& config = cached_output_configs[task_idx];

        if (config.is_binary) {
            // For sigmoid output: output_data[0] is the probability of the positive class
            float prob = (output_data[0] - config.zero_point) * config.scale;
            cached_results[task_idx][0] = 1.0f - prob; // negative class
            cached_results[task_idx][1] = prob;        // positive class
			continue;
        }
		
		for (int i = 0; i < config.num_classes; ++i) {
			cached_results[task_idx][i] = (output_data[i] - config.zero_point) * config.scale;
		}
    }
    return &cached_results; // Trả về con trỏ tới dữ liệu hợp lệ
}