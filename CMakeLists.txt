cmake_minimum_required(VERSION 3.20)

project(number_recognition LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CUDA_STANDARD 11)

set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -DDEBUG_MY_APP")

# ---- CUDA configuration ----
# May be overridden: cmake .. -DUSE_CUDA=OFF
option(USE_CUDA "Enable CUDA GPU acceleration" ON)

include(CheckLanguage)
if(USE_CUDA)
	check_language(CUDA)
	if(CMAKE_CUDA_COMPILER)
		enable_language(CUDA)
	else()
		set(USE_CUDA OFF)
	endif()
endif()

if(USE_CUDA)
	add_definitions(-DUSE_CUDA)
	message(STATUS "==== CUDA GPU acceleration: ENABLED ====")
	message(STATUS "  CUDA compiler: ${CMAKE_CUDA_COMPILER}")
else()
	set(USE_CUDA OFF)
	message(STATUS "==== CUDA GPU acceleration: DISABLED ====")
endif()

set(LIBPATH ${CMAKE_CURRENT_SOURCE_DIR}/lib)
set(EXECPATH ${CMAKE_CURRENT_SOURCE_DIR}/bin)
set(HEADPATH ${CMAKE_CURRENT_SOURCE_DIR}/include)
set(DEBUGPATH ${CMAKE_CURRENT_SOURCE_DIR}/debug)

include_directories(${HEADPATH})
include_directories(${HEADPATH}/cnn)
include_directories(${HEADPATH}/gui)
include_directories(${HEADPATH}/utils)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/src/cnn)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/src/gui)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/src/utils)

file(GLOB MAIN ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp)

message(STATUS "====main file search====")
message(STATUS ${MAIN})
message(STATUS "========================")

link_directories(${LIBPATH})
link_libraries(cnn)
link_libraries(gui)
link_libraries(utils)

set(EXECUTABLE_OUTPUT_PATH ${EXECPATH})

message(STATUS "====build type====")
message(STATUS ${CMAKE_BUILD_TYPE})
message(STATUS "==================")

if (CMAKE_BUILD_TYPE STREQUAL "Debug")
	add_definitions(-DDEBUG)
	set(EXECUTABLE_OUTPUT_PATH ${DEBUGPATH})
else()
	set(EXECUTABLE_OUTPUT_PATH ${EXECPATH})
endif()

message(STATUS "====executable output path====")
message(STATUS ${EXECUTABLE_OUTPUT_PATH})
message(STATUS "==============================")

add_executable(app ${MAIN})
