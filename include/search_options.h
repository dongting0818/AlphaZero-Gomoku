#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "board.h"

// ---------------------------------------------------------------------------
// Search configuration enums
// ---------------------------------------------------------------------------

// Top-level parallelization strategy from Chaslot et al. (2008).
enum class ParallelStrategy {
  kTree,
  kRoot,
  kLeaf,
};

// Synchronization mode used under Tree parallelization.
enum class TreeMode {
  kNone,
  kVirtualLoss,
  kWuUct,
};

// Budget limit mode for a single move search.
enum class SearchLimit {
  kPlayouts,
  kThinkTime,
};

inline constexpr const char* kParallelStrategyNames[] = {"tree", "root",
                                                         "leaf"};
inline constexpr const char* kTreeModeNames[] = {"none", "virtual_loss",
                                                 "wu_uct"};
inline constexpr const char* kSearchLimitNames[] = {"playouts", "think_time"};

// ---------------------------------------------------------------------------
// Search options
// ---------------------------------------------------------------------------

// Hyperparameters for pure MCTS search.
struct SearchOptions {
  static constexpr int kMaxThreads = 64;
  static constexpr float kDefaultCUct = 1.41421356f;  // sqrt(2)

  float c_uct = kDefaultCUct;
  int playouts = 3200;
  SearchLimit search_limit = SearchLimit::kPlayouts;
  int think_time_ms = 1000;

  ParallelStrategy parallel_strategy = ParallelStrategy::kTree;
  TreeMode tree_mode = TreeMode::kWuUct;
  float virtual_loss = 3.0f;
  int threads = 1;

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
  float win_rate = 0.0f;
};

// Accumulated MCTS phase durations (ms) and counters for a single search.
struct SearchTiming {
  double selection_ms = 0.0;
  double expansion_ms = 0.0;
  double rollout_ms = 0.0;
  double backup_ms = 0.0;

  std::int64_t playouts = 0;
  std::int64_t collisions = 0;
  std::int64_t nodes_allocated = 0;

  template <typename Visitor>
  static void ForEachDuration(Visitor&& visit) {
    visit("selection", &SearchTiming::selection_ms);
    visit("expansion", &SearchTiming::expansion_ms);
    visit("rollout", &SearchTiming::rollout_ms);
    visit("backup", &SearchTiming::backup_ms);
  }

  template <typename Visitor>
  static void ForEachCounter(Visitor&& visit) {
    visit("playouts", &SearchTiming::playouts);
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
