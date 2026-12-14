cmake_minimum_required(VERSION 3.20)

project(utils)

set(CMAKE_CXX_STANDARD 11)

include_directories(${HEADPATH})
include_directories(${HEADPATH}/utils)

file(GLOB SRC ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

message(STATUS "=====utils file search====")
message(STATUS ${SRC})
message(STATUS "==========================")
message(STATUS "")

set(LIBRARY_OUTPUT_PATH ${LIBPATH})

add_library(utils STATIC ${SRC})