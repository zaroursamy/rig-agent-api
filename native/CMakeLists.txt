cmake_minimum_required(VERSION 3.24)
project(rig_agent_native LANGUAGES C CXX)

include(FetchContent)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_UI OFF CACHE BOOL "" FORCE)
set(LLAMA_USE_PREBUILT_UI OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(LLAMA_SUBPROCESS OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_BLAS OFF CACHE BOOL "" FORCE)
set(GGML_METAL ON CACHE BOOL "" FORCE)
set(GGML_METAL_EMBED_LIBRARY ON CACHE BOOL "" FORCE)

# Qwen4 support and the chat handlers used by the bridge are tied to this version.
FetchContent_Declare(llama_cpp
    URL https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/v1.1.1
    URL_HASH SHA256=fc070bab744397dba8bff7caf1b14346ff6305418da6a456ac5b74e293e4ed7b)
FetchContent_MakeAvailable(llama_cpp)

add_library(rig_llama_bridge STATIC llama.cpp)
target_compile_features(rig_llama_bridge PRIVATE cxx_std_17)
target_include_directories(rig_llama_bridge PRIVATE "${llama_cpp_SOURCE_DIR}/tools/server")
target_link_libraries(rig_llama_bridge PRIVATE server-context)

# Package the bridge and its dependencies as a single archive for Cargo.
set(native_archive "${CMAKE_BINARY_DIR}/librig_llama_native.a")
find_program(APPLE_LIBTOOL libtool REQUIRED)
add_custom_command(OUTPUT "${native_archive}"
    COMMAND "${APPLE_LIBTOOL}" -static -o "${native_archive}"
        $<TARGET_FILE:rig_llama_bridge>
        $<TARGET_FILE:server-context>
        $<TARGET_FILE:mtmd>
        $<TARGET_FILE:llama-common>
        $<TARGET_FILE:llama-common-base>
        $<TARGET_FILE:cpp-httplib>
        $<TARGET_FILE:vendor-hash>
        $<TARGET_FILE:llama>
        $<TARGET_FILE:ggml>
        $<TARGET_FILE:ggml-cpu>
        $<TARGET_FILE:ggml-metal>
        $<TARGET_FILE:ggml-base>
    DEPENDS rig_llama_bridge server-context mtmd llama-common llama-common-base
        cpp-httplib vendor-hash llama ggml ggml-cpu ggml-metal ggml-base
    VERBATIM)
add_custom_target(rig_llama_native DEPENDS "${native_archive}")
