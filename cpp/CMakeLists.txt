cmake_minimum_required(VERSION 3.15)
project(driveeval_ttc_native CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Aggressive optimization for the kernel; safe at this size.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-O3 -Wall -Wextra -Wpedantic)
endif()

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_ttc_native
    src/ttc_core.cpp
    bindings/pybind.cpp
)

target_include_directories(_ttc_native PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

# Install into the driveeval package directory so `import driveeval._ttc_native`
# resolves after `pip install .` builds the extension.
install(TARGETS _ttc_native LIBRARY DESTINATION driveeval)
