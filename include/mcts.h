#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "game_position.h"
#include "search_options.h"

// Pure Monte Carlo Tree Search engine with OpenMP parallelization
// (Tree, Root, and Leaf strategies).
class MCTS {
 public:
  explicit MCTS(SearchOptions options = {},
                std::optional<std::uint64_t> seed = std::nullopt);
  MCTS(const MCTS&) = delete;
  MCTS& operator=(const MCTS&) = delete;
  ~MCTS();

  // Builds a fresh search tree from `position` and returns root move stats.
  std::vector<MoveStats> Search(const GamePosition& position,
                                SearchTiming* timing = nullptr);

  const SearchOptions& options() const { return options_; }

 private:
  SearchOptions options_;
  std::uint64_t seed_;
};
