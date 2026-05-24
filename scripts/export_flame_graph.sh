#!/bin/bash

sudo chown $USER:$USER perf.data

# B1: Đọc perf.data và chuyển thành text
perf script -i perf.data > perf.unfolded

# B2: Gom nhóm các call stack giống nhau
../FlameGraph/stackcollapse-perf.pl perf.unfolded > perf.folded

# B3: Vẽ biểu đồ SVG
../FlameGraph/flamegraph.pl perf.folded > cpu_profile.svg