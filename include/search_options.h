#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "board.h"

// ---------------------------------------------------------------------------
// Search configuration enums
// ---------------------------------------------------------------------------

// Synchronization mode for steering concurrent workers onto distinct paths.
enum class TreeMode {
  kNone,
  kVirtualLoss,
  kWuPuct,
};

// Budget limit mode for a single move search.
enum class SearchLimit {
  kPlayouts,
  kThinkTime,
};

inline constexpr const char* kTreeModeNames[] = {"none", "virtual_loss",
                                                 "wu_puct"};
inline constexpr const char* kSearchLimitNames[] = {"playouts", "think_time"};

// ---------------------------------------------------------------------------
// Search options
// ---------------------------------------------------------------------------

// Hyperparameters for AlphaZero MCTS search and move sampling.
struct SearchOptions {
  static constexpr int kMaxThreads = 64;

  float c_puct = 5.0f;
  int playouts = 400;
  float temperature = 1.0f;
  int num_sampling_moves = 30;

  SearchLimit search_limit = SearchLimit::kPlayouts;
  int think_time_ms = 1000;

  TreeMode tree_mode = TreeMode::kWuPuct;
  float virtual_loss = 1.0f;
  int threads = 1;
  int batch_size = 1;
  int batch_timeout_us = 1000;

  // Returns validation error messages, or an empty list if valid.
  std::vector<std::string> Validate() const;

  bool IsValid() const { return Validate().empty(); }

  // Returns a copy with any invalid fields reset to their defaults.
  SearchOptions Sanitized() const;
};

// ---------------------------------------------------------------------------
// Search results and telemetry
// ---------------------------------------------------------------------------

// Root-level statistics for a single candidate move.
struct MoveStats {
  Action action = -1;
  int visits = 0;
  float prior = 0.0f;
  float value = 0.0f;
};

// Accumulated MCTS phase durations (ms) and counters for a single search.
struct SearchTiming {
  double selection_ms = 0.0;
  double expansion_ms = 0.0;
  double evaluation_ms = 0.0;
  double inference_ms = 0.0;
  double backup_ms = 0.0;

  std::int64_t playouts = 0;
  std::int64_t batches = 0;
  std::int64_t batched_positions = 0;
  std::int64_t collisions = 0;
  std::int64_t nodes_allocated = 0;

  template <typename Visitor>
  static void ForEachDuration(Visitor&& visit) {
    visit("selection", &SearchTiming::selection_ms);
    visit("expansion", &SearchTiming::expansion_ms);
    visit("evaluation", &SearchTiming::evaluation_ms);
    visit("inference", &SearchTiming::inference_ms);
    visit("backup", &SearchTiming::backup_ms);
  }

  template <typename Visitor>
  static void ForEachCounter(Visitor&& visit) {
    visit("playouts", &SearchTiming::playouts);
    visit("batches", &SearchTiming::batches);
    visit("batched_positions", &SearchTiming::batched_positions);
    visit("collisions", &SearchTiming::collisions);
    visit("nodes_allocated", &SearchTiming::nodes_allocated);
  }

  SearchTiming& operator+=(const SearchTiming& other) {
    const auto add = [&](const char*, auto field) {
      this->*field += other.*field;
    };
    ForEachDuration(add);
    ForEachCounter(add);
    return *this;
  }
};
