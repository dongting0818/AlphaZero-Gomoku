#pragma once

#include <cstdint>

// Fast 64-bit PRNG (SplitMix64) suitable for per-thread MCTS rollouts.
class Rng {
 public:
  explicit Rng(std::uint64_t seed = 0x9e3779b97f4a7c15ULL);

  // Returns the next 64-bit pseudo-random value.
  std::uint64_t NextU64();

  // Returns a uniformly distributed integer in [0, bound).
  int NextIndex(int bound);

 private:
  std::uint64_t state_;
};
