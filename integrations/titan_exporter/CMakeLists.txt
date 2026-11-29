# Optional: writes AFMD files from TitanExchange's book builder. Nothing else here depends on it.
#   cmake -S integrations/titan_exporter -B build/titan -DTITAN_DIR=../TitanExchange
cmake_minimum_required(VERSION 3.24)
project(titan_exporter LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(TITAN_DIR "" CACHE PATH "TitanExchange checkout; empty fetches the pinned commit")
set(TITAN_COMMIT e741777869b02b8b1729910b9f989197206eb346)
foreach(opt TITAN_BUILD_TESTS TITAN_BUILD_BENCHMARKS TITAN_BUILD_TOOLS TITAN_WERROR)
  set(${opt} OFF CACHE BOOL "" FORCE)
endforeach()
if(TITAN_DIR)
  get_filename_component(TITAN_DIR "${TITAN_DIR}" ABSOLUTE BASE_DIR "${CMAKE_SOURCE_DIR}/../..")
  add_subdirectory(${TITAN_DIR} titan EXCLUDE_FROM_ALL)
else()
  include(FetchContent)
  FetchContent_Declare(titan GIT_REPOSITORY https://github.com/Hemanth-UF-CS/TitanExchange.git
                       GIT_TAG ${TITAN_COMMIT})
  FetchContent_MakeAvailable(titan)
endif()

add_executable(titan_export main.cpp)
target_include_directories(titan_export PRIVATE ../../cpp/include)
target_link_libraries(titan_export PRIVATE titan)
