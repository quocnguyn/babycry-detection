cmake_minimum_required(VERSION 3.16)
# Force CMake to use Clang
set(CMAKE_C_COMPILER clang)
set(CMAKE_CXX_COMPILER clang++)
set(CMAKE_CXX_STANDARD 17)

project(Mock_Inference_Test LANGUAGES CXX)

# 1. FIXED PATH: Point to the root directory (Removed the extra /tflite)
set(LITERT_SOURCE_DIR "/home/admin/LiteRT-2.1.3")
set(LITERT_BUILD_DIR "/home/admin/tflite_build")

# 2. Point to the internal FlatBuffers downloaded by LiteRT
set(FLATBUFFERS_INTERNAL_INCLUDE "${LITERT_BUILD_DIR}/flatbuffers/include")
set(FLATBUFFERS_INTERNAL_LIB "${LITERT_BUILD_DIR}/_deps/flatbuffers-build/libflatbuffers.a")

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -Wall -Wextra -ffast-math")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mcpu=cortex-a76")

# 3. THE MAGIC FIX: Automatically find all compiled dependencies!
# This grabs ruy, abseil, farmhash, fft2d, xnnpack, and pthreadpool
file(GLOB_RECURSE TFLITE_DEP_LIBS "${LITERT_BUILD_DIR}/_deps/*.a")
file(GLOB_RECURSE TFLITE_XNNPACK_LIBS "${LITERT_BUILD_DIR}/*xnnpack*.a")
file(GLOB_RECURSE TFLITE_PTHREADPOOL_LIBS "${LITERT_BUILD_DIR}/*pthreadpool*.a")
file(GLOB_RECURSE TFLITE_KLEIDIAI_LIBS "${LITERT_BUILD_DIR}/*kleidiai*.a")

# 1. Tạo một thư viện ảo (INTERFACE) tên là 'perf_flags'
add_library(perf_flags INTERFACE)

# 2. Gắn cờ cho thư viện ảo này
target_compile_options(perf_flags INTERFACE 
    -g -fno-omit-frame-pointer
)

set_source_files_properties(
    ${CMAKE_CURRENT_SOURCE_DIR}/deps/kissfft/kiss_fft.c
    ${CMAKE_CURRENT_SOURCE_DIR}/deps/kissfft/kiss_fftr.c
    PROPERTIES LANGUAGE CXX
)

# 3. Include directories
include_directories(
    ${LITERT_SOURCE_DIR}
    ${LITERT_BUILD_DIR}
    ${FLATBUFFERS_INTERNAL_INCLUDE}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/deps
)

add_executable(audio_capture_test
    ${CMAKE_CURRENT_SOURCE_DIR}/src/audio_capture.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/thread_safe_queue.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/test/audio_capture_test.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/filters/biquad.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/filters/chebyshev.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/audio_preprocessors.cpp
)

target_link_libraries(audio_capture_test
    portaudio
    pthread
)

add_executable(mfcc_test
    ${CMAKE_CURRENT_SOURCE_DIR}/deps/kissfft/kiss_fftr.c
    ${CMAKE_CURRENT_SOURCE_DIR}/deps/kissfft/kiss_fft.c
    ${CMAKE_CURRENT_SOURCE_DIR}/src/mfcc.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/test/mfcc_test.cpp
)

target_link_libraries(mfcc_test PRIVATE
    -ftree-vectorize
    -march=native
    perf_flags
)

add_executable(inference_test
    ${CMAKE_CURRENT_SOURCE_DIR}/deps/kissfft/kiss_fftr.c
    ${CMAKE_CURRENT_SOURCE_DIR}/deps/kissfft/kiss_fft.c
    ${CMAKE_CURRENT_SOURCE_DIR}/src/inference_engine.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/test/inference_test.cpp
)

target_link_libraries(inference_test PRIVATE
    -Wl,--start-group
    ${LITERT_BUILD_DIR}/libtensorflow-lite.a
    ${TFLITE_DEP_LIBS}
    ${TFLITE_XNNPACK_LIBS}
    ${TFLITE_PTHREADPOOL_LIBS}
    ${TFLITE_KLEIDIAI_LIBS}
    ${FLATBUFFERS_INTERNAL_LIB}
    -Wl,--end-group
    -mcpu=cortex-a76
    -mtune=cortex-a76
    -ftree-vectorize
    perf_flags
)

# Create the executable
add_executable(main_app
    ${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/mfcc.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/audio_preprocessors.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/deps/kissfft/kiss_fftr.c
    ${CMAKE_CURRENT_SOURCE_DIR}/deps/kissfft/kiss_fft.c
    # ${CMAKE_CURRENT_SOURCE_DIR}/deps/dr_wav/dr_wav.c
    ${CMAKE_CURRENT_SOURCE_DIR}/include/thread_safe_queue.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/audio_capture.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/output_handler.cpp
    # ${CMAKE_CURRENT_SOURCE_DIR}/src/system_profiler.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/inference_engine.cpp
)

# 4. Link the core engine and FORCE the linker to resolve circular dependencies
target_link_libraries(main_app
    -Wl,--start-group
    ${LITERT_BUILD_DIR}/libtensorflow-lite.a
    ${TFLITE_DEP_LIBS}
    ${TFLITE_XNNPACK_LIBS}
    ${TFLITE_PTHREADPOOL_LIBS}
    ${TFLITE_KLEIDIAI_LIBS}
    ${FLATBUFFERS_INTERNAL_LIB}
    -Wl,--end-group
    # samplerate
    -mcpu=cortex-a76
    -mtune=cortex-a76
    -ftree-vectorize
    pthread
    portaudio
    dl
    m
)