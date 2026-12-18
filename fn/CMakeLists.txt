# nemochonk-volta: dedicated NVIDIA Volta (sm_70) engine for Mistral 5 Nano.
# Trimmed from the Chinook / FNFL fn/ build to the targets nemochonk-volta needs:
# fnfl-borrowed (GGUF reader), fnfl-nemochonk, and fnfl-nemochonk-test.
# The server reaches the engine through fn/fnfl.h only; borrowed llama.cpp and ggml CPU
# code is reached through fn/borrowed/ only, no fn/ target links ggml-cuda, and
# fn/tools/check-includes.py fails the build otherwise.

add_library(fnfl-gpu-rt INTERFACE)
add_library(fnfl-gpu-blas INTERFACE)

enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
target_link_libraries(fnfl-gpu-rt INTERFACE CUDA::cudart)
target_link_libraries(fnfl-gpu-blas INTERFACE CUDA::cublas)
set(FNFL_GPU_STRICT_FLAGS "$<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;--ftz=false;--prec-div=true;--prec-sqrt=true;--fmad=true>")

set(FNFL_WARNINGS -Wall -Wextra)

function(fnfl_target_flags target)
    target_compile_features(${target} PRIVATE cxx_std_17)
    target_include_directories(${target} PUBLIC ${PROJECT_SOURCE_DIR})
    # Same compile definitions the untrimmed build passed to these targets.
    target_compile_definitions(${target} PUBLIC FNFL_MODEL_QWEN4=1 FNFL_QWEN4_TOPK=8)
    target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:${FNFL_WARNINGS}>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>")
    if (FNFL_WERROR)
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:-Werror>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Werror=all-warnings;-Xcompiler=-Werror>")
    endif()
    set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endfunction()

# the hub-header and no-borrowed-kernel rules, checked on every build of the targets below
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_custom_target(fnfl-check-includes
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/check-includes.py ${PROJECT_SOURCE_DIR}
    COMMENT "FNFL: checking the hub-header and no-borrowed-kernel rules"
    VERBATIM)

# borrowed llama.cpp and ggml CPU code, behind plain interfaces: the GGUF reader only. No GPU code
add_library(fnfl-borrowed STATIC
    borrowed/gguf_meta.cpp
    borrowed/gguf_meta.h
    borrowed/gguf_tensors.cpp
    borrowed/gguf_tensors.h
    borrowed/lora_merge.cpp
    borrowed/lora_merge.h)
fnfl_target_flags(fnfl-borrowed)
target_link_libraries(fnfl-borrowed PRIVATE llama ggml-base)
# borrowed headers are third-party code here: their own warnings are not fn/'s
target_include_directories(fnfl-borrowed SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/include
    ${PROJECT_SOURCE_DIR}/include)
add_dependencies(fnfl-borrowed fnfl-check-includes)

# Nemochonk (Mistral 5 Nano 95B-A7B) Volta (sm_70) engine
add_library(fnfl-nemochonk STATIC
    nemochonk/nemochonk.h
    nemochonk/nemochonk_types.h
    nemochonk/nemochonk_loader.cpp
    nemochonk/nemochonk_kernels.cuh
    nemochonk/nemochonk_kernels.cu
    nemochonk/nemochonk_prefill.cuh
    nemochonk/nemochonk_prefill.cu
    nemochonk/nemochonk_mtp.cuh
    nemochonk/nemochonk_mtp.cu
    nemochonk/nemochonk_engine.cpp)
fnfl_target_flags(fnfl-nemochonk)
target_compile_options(fnfl-nemochonk PRIVATE ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-nemochonk PUBLIC fnfl-borrowed fnfl-gpu-rt fnfl-gpu-blas)
add_dependencies(fnfl-nemochonk fnfl-check-includes)

# Nemochonk single-GPU kernel tests & microbenchmarks
add_executable(fnfl-nemochonk-test
    nemochonk/nemochonk_test.cu)
fnfl_target_flags(fnfl-nemochonk-test)
target_compile_options(fnfl-nemochonk-test PRIVATE ${FNFL_GPU_STRICT_FLAGS})
target_link_libraries(fnfl-nemochonk-test PRIVATE fnfl-nemochonk fnfl-borrowed fnfl-gpu-rt)
add_dependencies(fnfl-nemochonk-test fnfl-check-includes)
