# SPDX-License-Identifier: LicenseRef-MITNC-1.0
set(TARGET fnfl-nemochonk-multislot)
add_executable(${TARGET} fnfl-nemochonk-multislot.cpp)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR} ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(${TARGET} PRIVATE fnfl-nemochonk llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
