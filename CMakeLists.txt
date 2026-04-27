cmake_minimum_required(VERSION 3.20)
project(untitled2)

set(CMAKE_CXX_STANDARD 20)

set(CMAKE_PREFIX_PATH "C:/Users/zelen/OneDrive/Počítač/lib/libtorch")

# 2. Povedz CMake, aby v tej ceste našiel Torch
find_package(Torch REQUIRED)

# 3. Tvoj program
add_executable(untitled2 main.cpp)

# 4. Prepoj tvoj program s LibTorchom
target_link_libraries(untitled2 "${TORCH_LIBRARIES}")