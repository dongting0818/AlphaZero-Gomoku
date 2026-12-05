#pragma once

#include <cstdint>

#include "game_position.h"

// Fast 64-bit PRNG (SplitMix64) suitable for per-thread MCTS rollouts.
class FastRng {
 public:
  explicit FastRng(std::uint64_t seed = 0x9e3779b97f4a7c15ULL);

  std::uint64_t NextU64();

  // Returns a uniformly distributed integer in [0, bound).
  int NextIndex(int bound);

 private:
  std::uint64_t state_;
};

// Returns the terminal outcome in twice-wins scale from `player`'s perspective:
//   2 = win, 1 = draw, 0 = loss.
int TerminalTwiceWins(const GamePosition& position, Player player);

// Runs a uniform random rollout from `position` to a terminal state.
// Returns the outcome in twice-wins scale from `position.current_player()`'s
// perspective (2 = win, 1 = draw, 0 = loss).
int RunRandomRollout(GamePosition position, FastRng& rng);
