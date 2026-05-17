#include "inference_engine.hpp"
#include <iostream>
#include <cmath>
#include <algorithm>

InferenceEngine::InferenceEngine(const std::string& model_path, const EngineConfig& config) {
    model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
    if (!model) {
        std::cerr << "[InferenceEngine] Failed to load model from " << model_path << std::endl;
        return;
    }

    if (tflite::InterpreterBuilder(*model, resolver)(&interpreter) != kTfLiteOk) {
        std::cerr << "[InferenceEngine] Failed to build TFLite interpreter." << std::endl;
        return;
    }

    TfLiteXNNPackDelegateOptions xnnpack_options = TfLiteXNNPackDelegateOptionsDefault();
    xnnpack_options.num_threads = config.num_threads; // Lấy từ config
    xnnpack_delegate = TfLiteXNNPackDelegateCreate(&xnnpack_options);

    if (interpreter->ModifyGraphWithDelegate(xnnpack_delegate) != kTfLiteOk) {
        std::cerr << "[InferenceEngine] Warning: XNNPACK delegate not applied, using CPU fallback." << std::endl;
    }

    if (interpreter->AllocateTensors() != kTfLiteOk) {
        std::cerr << "[InferenceEngine] Failed to allocate tensors." << std::endl;
        return; // Bắt buộc dừng tại đây
    }

    // --- PRE-COMPUTE TENSORS METADATA ---
    TfLiteTensor* input_tensor = interpreter->tensor(interpreter->inputs()[0]);
    
    // Validate đúng kiểu dữ liệu INT8
    if (input_tensor->type != kTfLiteInt8) {
        std::cerr << "[InferenceEngine] Unsupported input type. Only INT8 is supported." << std::endl;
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
            std::cerr << "[InferenceEngine] Unsupported output type at task " << i << std::endl;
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
    std::cout << "[InferenceEngine] Ready: " << model_path 
              << " | Threads: " << config.num_threads 
              << " | Input Size: " << cached_input_elements << std::endl;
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
        
        other.xnnpack_delegate = nullptr;
        other.ready = false;
    }
    return *this;
}

const std::vector<std::vector<float>>* InferenceEngine::predict(const std::vector<float>& features) {
    if (!ready) {
        std::cerr << "[InferenceEngine] Error: Engine is not ready." << std::endl;
        return nullptr;
    }
    
    if (features.size() != cached_input_elements) {
        std::cerr << "[InferenceEngine] Input size mismatch: expected " 
                  << cached_input_elements << ", got " << features.size() << std::endl;
        return nullptr;
    }

    int8_t* input_data = interpreter->typed_input_tensor<int8_t>(0);
    for (size_t i = 0; i < features.size(); ++i) {
        float raw_quantized = std::round(features[i] * cached_input_inv_scale) + cached_input_zero_point;
        input_data[i] = static_cast<int8_t>(std::clamp(static_cast<int>(raw_quantized), -128, 127));
    }

    if (interpreter->Invoke() != kTfLiteOk) {
        std::cerr << "[InferenceEngine] Failed to invoke interpreter." << std::endl;
        return nullptr;
    }

    for (size_t task_idx = 0; task_idx < cached_output_configs.size(); ++task_idx) {
        int8_t* output_data = interpreter->typed_output_tensor<int8_t>(task_idx);
        const auto& config = cached_output_configs[task_idx];

        if (config.is_binary) {
            // For sigmoid output: output_data[0] is the probability of the positive class
            float prob = (output_data[0] - config.zero_point) * config.scale;
            cached_results[task_idx][0] = 1.0f - prob; // negative class
            cached_results[task_idx][1] = prob;        // positive class
        } else {
            for (int i = 0; i < config.num_classes; ++i) {
                cached_results[task_idx][i] = (output_data[i] - config.zero_point) * config.scale;
            }
        }
    }

    return &cached_results; // Trả về con trỏ tới dữ liệu hợp lệ
}