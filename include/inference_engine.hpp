#pragma once
#include "tflite/interpreter.h"
#include "tflite/kernels/register.h"
#include "tflite/model.h"
#include "tflite/delegates/xnnpack/xnnpack_delegate.h"

#include <vector>
#include <string>
#include <memory>
#include <optional>
#include "logging/diagnostics.hpp"

// Expose cấu hình để dễ test trên các phần cứng khác nhau
struct EngineConfig {
    int num_threads = 1;
};

class InferenceEngine {
public:
    InferenceEngine(const std::string& model_path,
                    const EngineConfig& config,
                    std::shared_ptr<ILogger> logger);
    ~InferenceEngine();

    // --- RULE OF FIVE: Chặn Copy, Cho phép Move an toàn ---
    InferenceEngine(const InferenceEngine&) = delete;
    InferenceEngine& operator=(const InferenceEngine&) = delete;
    InferenceEngine(InferenceEngine&& other) noexcept;
    InferenceEngine& operator=(InferenceEngine&& other) noexcept;

    // Trả về pointer để caller biết thao tác có thành công hay không (nullptr = lỗi)
    const std::vector<std::vector<float>>* predict(const std::vector<float>& features);

    bool is_ready() const { return ready; }

private:
    std::unique_ptr<tflite::FlatBufferModel> model;
    tflite::ops::builtin::BuiltinOpResolver resolver;
    std::unique_ptr<tflite::Interpreter> interpreter;
    TfLiteDelegate* xnnpack_delegate = nullptr; 
    bool ready = false;

    std::shared_ptr<ILogger> logger_;

    // Biến lưu trạng thái nội bộ
    size_t cached_input_elements = 0;
    float cached_input_inv_scale = 0.0f;
    int cached_input_zero_point = 0;

    struct TaskConfig {
        float scale;
        int zero_point;
        int num_classes;
        bool is_binary; // Cờ đánh dấu rõ ràng cho sigmoid
    };
    std::vector<TaskConfig> cached_output_configs;
    
    std::vector<std::vector<float>> cached_results; 
};