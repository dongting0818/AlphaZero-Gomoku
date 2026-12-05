cmake_minimum_required(VERSION 3.28)
project(gomoku CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Optional ThreadSanitizer build for verifying parallel MCTS branches.
option(GOMOKU_TSAN "Build with ThreadSanitizer" OFF)
if (GOMOKU_TSAN)
  add_compile_options(-fsanitize=thread -g)
  add_link_options(-fsanitize=thread)
endif()

# Build bundled third-party dependencies (GLFW and Dear ImGui).
add_subdirectory(third_party)

find_package(OpenMP REQUIRED)

include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_LIBRARIES OpenMP::OpenMP_CXX)
check_cxx_source_compiles("
  #include <omp.h>
  int main() {
    omp_lock_t lock;
    omp_init_lock_with_hint(&lock, omp_sync_hint_uncontended);
    omp_destroy_lock(&lock);
    return 0;
  }" GOMOKU_OMP_LOCK_HINTS)
unset(CMAKE_REQUIRED_LIBRARIES)

find_package(OpenGL REQUIRED)

# Pure C++ core library (rules, game state, file I/O, MCTS, simulation).
add_library(gomoku_core STATIC
  src/ai_player.cpp
  src/board.cpp
  src/configuration.cpp
  src/file_manager.cpp
  src/game.cpp
  src/game_position.cpp
  src/game_record.cpp
  src/match.cpp
  src/mcts.cpp
  src/mcts_leaf.cpp
  src/mcts_root.cpp
  src/mcts_tree.cpp
  src/replay_controller.cpp
  src/rng.cpp
  src/rollout.cpp
  src/search_options.cpp
  src/simulation.cpp
)
target_include_directories(gomoku_core PUBLIC include)
target_compile_options(gomoku_core PRIVATE -Wall -Wextra)
target_link_libraries(gomoku_core PUBLIC OpenMP::OpenMP_CXX)
if (GOMOKU_OMP_LOCK_HINTS)
  target_compile_definitions(gomoku_core PUBLIC GOMOKU_OMP_LOCK_HINTS)
endif()

# Main executable (GUI by default, headless with --simulation).
add_executable(gomoku
  src/main.cpp
  src/app.cpp
  src/grid.cpp
)
target_include_directories(gomoku PRIVATE include)
target_compile_options(gomoku PRIVATE -Wall -Wextra)
target_link_libraries(gomoku PRIVATE gomoku_core imgui glfw OpenGL::GL)

# Automated tests (enabled by default; disable with -DBUILD_TESTING=OFF).
include(CTest)
if (BUILD_TESTING)
  add_executable(gomoku_core_tests tests/core_tests.cpp)
  target_compile_options(gomoku_core_tests PRIVATE -Wall -Wextra)
  target_link_libraries(gomoku_core_tests PRIVATE gomoku_core)
  add_test(NAME core COMMAND gomoku_core_tests)

  add_executable(gomoku_simulation_tests tests/simulation_tests.cpp)
  target_compile_options(gomoku_simulation_tests PRIVATE -Wall -Wextra)
  target_link_libraries(gomoku_simulation_tests PRIVATE gomoku_core)
  add_test(NAME simulation COMMAND gomoku_simulation_tests)

  add_test(NAME cli COMMAND ${CMAKE_COMMAND}
    "-DGOMOKU_EXECUTABLE=$<TARGET_FILE:gomoku>"
    -P "${PROJECT_SOURCE_DIR}/tests/cli_tests.cmake")
endif()
