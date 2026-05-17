#!/bin/bash

# ==========================================
# CẤU HÌNH ĐƯỜNG DẪN EXECUTABLE
# ==========================================
# Trỏ đường dẫn này tới file thực thi mà CMake vừa build ra.
# Dựa trên log của bạn, file này tên là 'mfcc_test'.
# Nếu bạn chạy script ở thư mục gốc, đường dẫn thường là ./build/mfcc_test
EXECUTABLE=$1

echo "=========================================="
echo "🚀 BẮT ĐẦU QUY TRÌNH PROFILING VỚI PERF"
echo "=========================================="

# Kiểm tra xem file thực thi có tồn tại không
if [ ! -f "$EXECUTABLE" ]; then
    echo "❌ Không tìm thấy file: $EXECUTABLE"
    echo "Vui lòng chạy 'make' trong thư mục build trước, hoặc sửa lại biến EXECUTABLE."
    exit 1
fi

# 1. CHẠY PERF RECORD VỚI TẦN SỐ CAO
# -F 9999: Lấy mẫu cực nhanh (9999 lần/giây)
# -g --call-graph dwarf: Truy vết gọi hàm cực sâu qua chuẩn DWARF
echo "[1/2] Đang ghi dữ liệu CPU (Cần quyền sudo)..."
sudo perf record -F 9999 -g --call-graph dwarf -- "$EXECUTABLE"

if [ $? -ne 0 ]; then
    echo "❌ Lỗi khi chạy perf record."
    exit 1
fi
echo "✅ Ghi dữ liệu thành công vào file perf.data"

# 2. HIỂN THỊ BÁO CÁO
echo "[2/2] Đang mở giao diện phân tích..."
# Hiển thị dạng cây, lọc các hàm chiếm > 0.5% CPU
sudo perf report -g 'graph,0.5,caller' --no-children