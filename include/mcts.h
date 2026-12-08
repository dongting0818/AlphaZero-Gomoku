#pragma once

#include <memory>
#include <vector>

#include "game_position.h"
#include "policy_value_network.h"
#include "search_options.h"

// AlphaZero Monte Carlo Tree Search engine with OpenMP tree parallelization
// (lock-free atomic tree, reusable node pools, and cache-line alignment).
class MCTS {
 public:
  explicit MCTS(SearchOptions options = {});
  MCTS(const MCTS&) = delete;
  MCTS& operator=(const MCTS&) = delete;
  ~MCTS();

  // Builds a fresh search tree from `position` and returns root move stats.
  std::vector<MoveStats> Search(const GamePosition& position,
                                PolicyValueEvaluator& evaluator,
                                SearchTiming* timing = nullptr);

  const SearchOptions& options() const { return options_; }

 private:
  struct PoolCache;

  SearchOptions options_;
  std::unique_ptr<PoolCache> pool_cache_;
};
