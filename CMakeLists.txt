cmake_minimum_required(VERSION 3.24)

# Must be set before project() so that CUDA language detection sees it.
set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures")

project(scalable_gr LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Sources are globbed, and a target exists only once it has sources.
file(GLOB SGR_CORE_SOURCES CONFIGURE_DEPENDS
  src/core/*.cpp src/stages/*.cpp src/ref/*.cpp src/trace/*.cpp)
file(GLOB SGR_GPU_SOURCES CONFIGURE_DEPENDS src/gpu/*.cu)
file(GLOB SGR_APP_SOURCES CONFIGURE_DEPENDS src/app/*.cpp)
file(GLOB SGR_TEST_SOURCES CONFIGURE_DEPENDS tests/cpp/*.cpp tests/cpp/*.cu)
# synth_main.cpp is its own executable; the rest of src/app is the router.
list(REMOVE_ITEM SGR_APP_SOURCES ${CMAKE_SOURCE_DIR}/src/app/synth_main.cpp)

# Libraries that exist so far, in link order.
set(SGR_LIBS "")

if(SGR_CORE_SOURCES)
  add_library(sgr_core STATIC ${SGR_CORE_SOURCES})
  target_include_directories(sgr_core PUBLIC src)
  list(APPEND SGR_LIBS sgr_core)
endif()

if(SGR_GPU_SOURCES)
  add_library(sgr_gpu STATIC ${SGR_GPU_SOURCES})
  target_include_directories(sgr_gpu PUBLIC src)
  target_link_libraries(sgr_gpu PUBLIC ${SGR_LIBS})
  list(PREPEND SGR_LIBS sgr_gpu)
endif()

if(EXISTS ${CMAKE_SOURCE_DIR}/src/app/main.cpp)
  add_executable(scalable-gr ${SGR_APP_SOURCES})
  target_include_directories(scalable-gr PRIVATE src)
  target_link_libraries(scalable-gr PRIVATE ${SGR_LIBS})
endif()

if(EXISTS ${CMAKE_SOURCE_DIR}/src/app/synth_main.cpp)
  add_executable(sgr_synth src/app/synth_main.cpp)
  # The synthetic cases live with the tests (tests/cpp/synth.h).
  target_include_directories(sgr_synth PRIVATE src tests/cpp)
  target_link_libraries(sgr_synth PRIVATE ${SGR_LIBS})
endif()

enable_testing()

# router.cpp is the part of the app that the tests call directly.
add_executable(sgr_tests ${SGR_TEST_SOURCES} src/app/router.cpp)
target_include_directories(sgr_tests PRIVATE src tests/cpp)
target_link_libraries(sgr_tests PRIVATE ${SGR_LIBS})
add_test(NAME cpp COMMAND sgr_tests)
