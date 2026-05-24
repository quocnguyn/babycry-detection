#!/bin/bash

# ==========================================
# CẤU HÌNH ĐƯỜNG DẪN EXECUTABLE
# ==========================================
EXECUTABLE=$1

echo "=========================================="
echo "🚀 BẮT ĐẦU QUY TRÌNH PROFILING VỚI PERF"
echo "=========================================="

if [ ! -f "$EXECUTABLE" ]; then
    echo "❌ Không tìm thấy file: $EXECUTABLE"
    echo "Vui lòng chạy 'make' trong thư mục build trước, hoặc sửa lại biến EXECUTABLE."
    exit 1
fi

# THỜI GIAN ĐO CỐ ĐỊNH (Giây)
# Lệnh timeout sẽ tự động gửi tín hiệu dừng (SIGINT) sau thời gian này
DURATION=30 

# BẢO VỆ SCRIPT KHI BẤM CTRL+C
# Lệnh trap giúp bash script không bị văng khi người dùng bấm Ctrl+C thủ công.
trap "echo -e '\n[Nhận lệnh dừng] Đợi perf lưu dữ liệu...'" INT

echo "[1/2] Đang ghi dữ liệu CPU trong ${DURATION} giây (Có thể bấm Ctrl+C để dừng sớm)..."

# Chạy perf qua timeout. 
# Hạ tần số lấy mẫu (-F) xuống 999 hoặc 99 để tránh crash/overhead do quá tải.
sudo timeout -s INT ${DURATION}s perf record -F 999 -g --call-graph dwarf -- "$EXECUTABLE"

# Khôi phục lại hành vi Ctrl+C mặc định của hệ thống
trap - INT

# Đợi perf xả buffer dữ liệu từ RAM xuống ổ cứng
sleep 2

if [ ! -f "perf.data" ]; then
    echo "❌ Lỗi: Không tạo được file perf.data."
    exit 1
fi
echo "✅ Ghi dữ liệu thành công vào file perf.data"

echo "[2/2] Chuyển đổi dữ liệu và vẽ Flame Graph..."
# Gọi thẳng file export_flame_graph.sh trong cùng dự án
if [ -f "../scripts/export_flame_graph.sh" ]; then
    bash ../scripts/export_flame_graph.sh
else
    echo "❌ Không tìm thấy ../scripts/export_flame_graph.sh"
    # Fallback nếu không thấy script tự động
    sudo chown $USER:$USER perf.data
    perf script -i perf.data > perf.unfolded
    ../FlameGraph/stackcollapse-perf.pl perf.unfolded > perf.folded
    ../FlameGraph/flamegraph.pl perf.folded > cpu_profile.svg
fi

echo "🎉 Hoàn tất! Hãy mở file cpu_profile.svg trên trình duyệt."