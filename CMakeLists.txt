cmake_minimum_required(VERSION 3.16)
# Force CMake to use Clang
set(CMAKE_C_COMPILER clang)
set(CMAKE_CXX_COMPILER clang++)
set(CMAKE_CXX_STANDARD 17)

project(Cry_Detection_System LANGUAGES C CXX)

set(LITERT_SOURCE_DIR "/home/admin/LiteRT-2.1.3")
set(LITERT_BUILD_DIR "/home/admin/tflite_build")
set(FLATBUFFERS_INTERNAL_INCLUDE "${LITERT_BUILD_DIR}/flatbuffers/include")
set(FLATBUFFERS_INTERNAL_LIB "${LITERT_BUILD_DIR}/_deps/flatbuffers-build/libflatbuffers.a")

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -Wall -Wextra -ffast-math -mcpu=cortex-a76")

# =========================================================
# LOGGING AND PROFILER: Always enabled with separate implementations
# =========================================================
message(STATUS "Build Mode: PRODUCTION with Always-On Logging")
# =========================================================

file(GLOB_RECURSE TFLITE_DEP_LIBS "${LITERT_BUILD_DIR}/_deps/*.a")
file(GLOB_RECURSE TFLITE_XNNPACK_LIBS "${LITERT_BUILD_DIR}/*xnnpack*.a")
file(GLOB_RECURSE TFLITE_PTHREADPOOL_LIBS "${LITERT_BUILD_DIR}/*pthreadpool*.a")
file(GLOB_RECURSE TFLITE_KLEIDIAI_LIBS "${LITERT_BUILD_DIR}/*kleidiai*.a")

add_library(perf_flags INTERFACE)
target_compile_options(perf_flags INTERFACE -g -fno-omit-frame-pointer)

# Dependency library: kissfft (built as C, warnings suppressed)
add_library(kissfft STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/deps/kissfft/kiss_fftr.c
    ${CMAKE_CURRENT_SOURCE_DIR}/deps/kissfft/kiss_fft.c
)
target_compile_options(kissfft PRIVATE -w)
target_include_directories(kissfft PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/deps)

# TARGET CHÍNH
add_executable(main_app
    ${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/mfcc.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/audio_preprocessors.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/audio_capture.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/output_handler.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/inference_engine.cpp
	${CMAKE_CURRENT_SOURCE_DIR}/src/audio_stream_adapter.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/logging/async_logger.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/logging/async_profiler.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/logging/log_utils.hpp
    ${DEBUG_SOURCES}
)

target_include_directories(main_app
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_include_directories(main_app SYSTEM PRIVATE
    ${LITERT_SOURCE_DIR}
    ${LITERT_BUILD_DIR}
    ${FLATBUFFERS_INTERNAL_INCLUDE}
    ${CMAKE_CURRENT_SOURCE_DIR}/deps
)

target_link_libraries(main_app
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
    kissfft
    pthread
    portaudio
    dl
    m
)