cmake_minimum_required(VERSION 3.20)

project(cnn)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CUDA_STANDARD 11)

include_directories(${HEADPATH})
include_directories(${HEADPATH}/cnn)
include_directories(${HEADPATH}/utils)

file(GLOB SRC_CPP ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)
file(GLOB SRC_CU  ${CMAKE_CURRENT_SOURCE_DIR}/*.cu)

message(STATUS "=====cnn file search====")
message(STATUS "  C++: ${SRC_CPP}")
if(USE_CUDA)
	message(STATUS "  CU:  ${SRC_CU}")
endif()
message(STATUS "========================")
message(STATUS "")

set(LIBRARY_OUTPUT_PATH ${LIBPATH})

if(USE_CUDA)
	# CUDA runtime library
	find_package(CUDAToolkit REQUIRED)

	add_library(cnn STATIC ${SRC_CPP} ${SRC_CU})
	target_compile_definitions(cnn PRIVATE $<$<COMPILE_LANGUAGE:CXX>:USE_CUDA>)
	target_include_directories(cnn PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
	target_link_libraries(cnn PUBLIC CUDA::cudart)
else()
	add_library(cnn STATIC ${SRC_CPP})
endif()
