#pragma once

// Một bộ lọc Biquad tiêu chuẩn sử dụng kiến trúc Direct Form II Transposed
class BiquadFilter {
private:
    float b0, b1, b2, a1, a2;
    float z1, z2;

public:
    // Cần constructor mặc định để khởi tạo mảng/vector hoặc khi chưa có hệ số
    BiquadFilter() : b0(1), b1(0), b2(0), a1(0), a2(0), z1(0.0f), z2(0.0f) {}

    BiquadFilter(float b0, float b1, float b2, float a1, float a2) 
        : b0(b0), b1(b1), b2(b2), a1(a1), a2(a2), z1(0.0f), z2(0.0f) {}

    // Hàm process xử lý từng sample (có inline để tối ưu tốc độ gọi hàm)
    inline float process(float input) {
        float output = input * b0 + z1;
        z1 = input * b1 + z2 - output * a1;
        z2 = input * b2 - output * a2;
        return output;
    }
    
    // Bổ sung hàm cập nhật hệ số trong trường hợp cần thay đổi bộ lọc động (VD: đổi dải tần)
    void setCoefficients(float _b0, float _b1, float _b2, float _a1, float _a2) {
        b0 = _b0; b1 = _b1; b2 = _b2;
        a1 = _a1; a2 = _a2;
    }
    
    // Reset trạng thái bộ lọc (quan trọng khi bắt đầu xử lý một luồng âm thanh mới)
    void reset() {
        z1 = 0.0f;
        z2 = 0.0f;
    }
};