cmake_minimum_required(VERSION 3.20)
project(LBP VERSION 1.0.0 LANGUAGES C CXX)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(LBP_NATIVE      "Compile with -march=native (the flags of the paper's binary)"              ON)
option(LBP_SANITIZE    "Build with -fsanitize=address,undefined"                                    OFF)
option(LBP_BUILD_TESTS "Build the tests (ctest)"                                                     ON)
option(LBP_LONG_TESTS  "Also register the long regression tests (hours)"                             OFF)
set(LBP_INSTANCES_DIR "${PROJECT_SOURCE_DIR}/instances" CACHE PATH
    "BPPLIB instances in their published folder layout (scripts/get_instances.sh); tests that read them are disabled without them")
# HiGHS: the version of the paper (v1.11.0), checked out by tag and verified by its commit
set(LBP_HIGHS_TAG    "v1.11.0" CACHE STRING "HiGHS git tag")
set(LBP_HIGHS_COMMIT "364c83a51e44ba6c27def9c8fc1a49b1daf5ad5c" CACHE STRING "HiGHS commit of LBP_HIGHS_TAG (verified after the fetch)")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(CMAKE_C_COMPILER_ID STREQUAL "GNU" AND CMAKE_C_COMPILER_VERSION VERSION_LESS 12)
  message(FATAL_ERROR "GCC >= 12 required (found ${CMAKE_C_COMPILER_VERSION})")
endif()

if(LBP_NATIVE)
  set(LBP_ARCH_FLAGS "-march=native")
else()
  set(LBP_ARCH_FLAGS "")
endif()
set(CMAKE_C_FLAGS_RELEASE   "-O3 ${LBP_ARCH_FLAGS} -DNDEBUG")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 ${LBP_ARCH_FLAGS} -DNDEBUG")

find_package(OpenMP REQUIRED COMPONENTS C CXX)
find_package(Threads REQUIRED)

if(LBP_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
  add_link_options(-fsanitize=address,undefined)
endif()

# ---------------------------------------------------------------------------
# Knapsack kernels: one source set, two libraries (ks_small: 32-bit weights, ks_large: 64-bit weights).
# ---------------------------------------------------------------------------
set(LBP_KS_CFLAGS -Wall -Wextra -Werror)
add_library(ks_small STATIC)
add_library(ks_large STATIC)
set(LBP_KS_SOURCES
  src/kernels/ks_common.c
  third_party/combo/combo.c
  third_party/bouknap/bouknap.c
  src/kernels/ssknap/ssknap.c
  src/kernels/fknap/fknap.c
  src/kernels/gibbsknap/gibbsknap.c
  src/kernels/enumknap/enumknap.c
  src/kernels/graphknap/graphknap.c)
set(LBP_KS_INCLUDES
  ${PROJECT_SOURCE_DIR}/src/kernels/include
  ${PROJECT_SOURCE_DIR}/src/kernels
  ${PROJECT_SOURCE_DIR}/third_party/combo
  ${PROJECT_SOURCE_DIR}/third_party/bouknap
  ${PROJECT_SOURCE_DIR}/src/kernels/ssknap
  ${PROJECT_SOURCE_DIR}/src/kernels/fknap
  ${PROJECT_SOURCE_DIR}/src/kernels/gibbsknap
  ${PROJECT_SOURCE_DIR}/src/kernels/enumknap
  ${PROJECT_SOURCE_DIR}/src/kernels/graphknap)
foreach(cfg small large)
  string(TOUPPER ${cfg} CFG)
  target_sources(ks_${cfg} PRIVATE ${LBP_KS_SOURCES})
  target_include_directories(ks_${cfg} PUBLIC ${LBP_KS_INCLUDES})
  target_compile_definitions(ks_${cfg} PRIVATE KS_${CFG})
  target_compile_options(ks_${cfg} PRIVATE ${LBP_KS_CFLAGS})
  target_link_libraries(ks_${cfg} PUBLIC OpenMP::OpenMP_C m)
endforeach()

# ---------------------------------------------------------------------------
# HiGHS (the only LP / MIP solver)
# ---------------------------------------------------------------------------
include(FetchContent)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING_SAVED ${BUILD_TESTING})
set(FAST_BUILD ON CACHE BOOL "" FORCE)
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(ZLIB OFF CACHE BOOL "" FORCE)
FetchContent_Declare(highs
  GIT_REPOSITORY https://github.com/ERGO-Code/HiGHS.git
  GIT_TAG        ${LBP_HIGHS_TAG}
  GIT_SHALLOW    TRUE
  SYSTEM)
set(BUILD_TESTING OFF)   # HiGHS registers its own tests otherwise
FetchContent_MakeAvailable(highs)
find_package(Git QUIET)
if(GIT_FOUND AND EXISTS "${highs_SOURCE_DIR}/.git")
  execute_process(COMMAND ${GIT_EXECUTABLE} -C ${highs_SOURCE_DIR} rev-parse HEAD OUTPUT_VARIABLE _highs_head OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT _highs_head STREQUAL LBP_HIGHS_COMMIT)
    message(FATAL_ERROR "HiGHS ${LBP_HIGHS_TAG}: commit ${_highs_head}, expected ${LBP_HIGHS_COMMIT}")
  endif()
endif()
# HiGHS's own debug assertions stay off in every build type (its MIP asserts in the primal-dual integral statistics of time-limited MIPs
# in a Debug build); the sanitizers still instrument it
if(TARGET highs)
  target_compile_definitions(highs PRIVATE NDEBUG)
endif()
set(BUILD_TESTING ${BUILD_TESTING_SAVED})

# ---------------------------------------------------------------------------
# The solver library, the command line and the checker
# ---------------------------------------------------------------------------
# per-configuration kernel wrappers (each source compiled twice)
set(LBP_KERNEL_DISPATCH src/solver/kernels/ComboDispatch.cpp src/solver/kernels/BouknapDispatch.cpp src/solver/kernels/SsknapDispatch.cpp
    src/solver/kernels/FknapDispatch.cpp src/solver/kernels/GibbsDispatch.cpp src/solver/kernels/EnumknapDispatch.cpp
    src/solver/kernels/GraphknapDispatch.cpp)
foreach(cfg small large)
  string(TOUPPER ${cfg} CFG)
  add_library(lbp_kd_${cfg} OBJECT ${LBP_KERNEL_DISPATCH})
  target_compile_definitions(lbp_kd_${cfg} PRIVATE KS_${CFG})
  target_include_directories(lbp_kd_${cfg} PRIVATE ${PROJECT_SOURCE_DIR}/include $<TARGET_PROPERTY:ks_${cfg},INTERFACE_INCLUDE_DIRECTORIES>)
  target_compile_options(lbp_kd_${cfg} PRIVATE -Wall -Wextra)
endforeach()

add_library(lbp_core STATIC
  $<TARGET_OBJECTS:lbp_kd_small>
  $<TARGET_OBJECTS:lbp_kd_large>
  src/solver/io/Instance.cpp
  src/solver/kernels/KernelCheck.cpp
  src/solver/lehmer/Lehmer.cpp
  src/solver/heur/Fit.cpp
  src/solver/heur/SS.cpp
  src/solver/bounds/Bounds.cpp
  src/solver/cg/Entropic.cpp
  src/solver/cg/ColumnPool.cpp
  src/solver/cg/Pricer.cpp
  src/solver/cg/NodePricer.cpp
  src/solver/cg/SplitPricer.cpp
  src/solver/cg/GraphPricer.cpp
  src/solver/cg/Farkas.cpp
  src/solver/bp/BranchPrice.cpp
  src/solver/bp/Fixing.cpp
  src/solver/bp/GraphFinish.cpp
  src/solver/bp/GraphSearch.cpp
  src/solver/bp/GCheck.cpp
  src/solver/bp/RootCuts.cpp
  src/solver/bp/ExactCover.cpp
  src/solver/bp/Pps.cpp
  src/solver/bp/Xred.cpp
  src/solver/bp/Backdoor.cpp
  src/solver/bp/XCheck.cpp
  src/solver/bp/Post21.cpp
  src/solver/cg/ColGen.cpp
  src/solver/io/Readers.cpp
  src/solver/Threads.cpp
  src/solver/lp/LpStubs.cpp
  src/solver/lp/HighsBackend.cpp)
target_include_directories(lbp_core PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_compile_definitions(lbp_core PRIVATE LBP_REPO_DIR="${PROJECT_SOURCE_DIR}")
target_compile_definitions(lbp_core PUBLIC LBP_HAVE_HIGHS)
target_compile_options(lbp_core PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(lbp_core PUBLIC ks_small ks_large OpenMP::OpenMP_CXX Threads::Threads)
target_link_libraries(lbp_core PRIVATE highs::highs)

add_executable(lbp apps/lbp/main.cpp)
target_compile_options(lbp PRIVATE -Wall -Wextra -Wpedantic)
target_compile_definitions(lbp PRIVATE LBP_VERSION="${PROJECT_VERSION}")
target_link_libraries(lbp PRIVATE lbp_core)

add_executable(xcheck apps/xcheck/main.cpp)
target_compile_options(xcheck PRIVATE -Wall -Wextra -Wpedantic)
target_compile_definitions(xcheck PRIVATE LBP_VERSION="${PROJECT_VERSION}")
target_link_libraries(xcheck PRIVATE lbp_core)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(LBP_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

message(STATUS "lbp ${PROJECT_VERSION}: build type ${CMAKE_BUILD_TYPE}, native ${LBP_NATIVE}, sanitizers ${LBP_SANITIZE}, HiGHS ${LBP_HIGHS_TAG}")
message(STATUS "lbp: instances for the tests: ${LBP_INSTANCES_DIR}")
