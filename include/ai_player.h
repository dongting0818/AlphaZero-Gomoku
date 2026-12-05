#pragma once

#include <cstdint>
#include <optional>

#include "mcts.h"
#include "rollout.h"

// Selects moves for an AI player using pure MCTS.
class AIPlayer {
 public:
  explicit AIPlayer(SearchOptions options = {},
                    std::optional<std::uint64_t> seed = std::nullopt);

  AIPlayer(const AIPlayer&) = delete;
  AIPlayer& operator=(const AIPlayer&) = delete;

  // Runs MCTS on `position` and returns the chosen move, or std::nullopt if
  // the position is terminal.
  std::optional<Action> PickMove(const GamePosition& position,
                                 SearchTiming* timing = nullptr);

  const SearchOptions& options() const { return mcts_.options(); }

 private:
  MCTS mcts_;
  FastRng rng_;
};
