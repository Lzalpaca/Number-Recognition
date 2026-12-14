cmake_minimum_required(VERSION 3.20)

project(gui)

set(CMAKE_CXX_STANDARD 11)

include_directories(${HEADPATH})
include_directories(${HEADPATH}/cnn)
include_directories(${HEADPATH}/gui)
include_directories(${HEADPATH}/utils)

file(GLOB SRC ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

message(STATUS "=====gui file search====")
message(STATUS ${SRC})
message(STATUS "========================")
message(STATUS "")

link_directories(${LIBPATH})
link_libraries(cnn)

set(LIBRARY_OUTPUT_PATH ${LIBPATH})

add_library(gui STATIC ${SRC})