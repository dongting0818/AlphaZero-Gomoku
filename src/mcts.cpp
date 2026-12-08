#include "mcts.h"

#include <random>
#include <stdexcept>

#include "mcts_internal.h"
#include "rng.h"

namespace {

// Uses the provided seed, or falls back to hardware entropy.
std::uint64_t ResolveSeed(std::optional<std::uint64_t> seed) {
  if (seed) return *seed;

  std::random_device rd;
  return (static_cast<std::uint64_t>(rd()) << 32) ^
         static_cast<std::uint64_t>(rd());
}

}  // namespace

MCTS::MCTS(SearchOptions options, std::optional<std::uint64_t> seed)
    : options_(options),
      seed_(ResolveSeed(seed)),
      pool_cache_(std::make_unique<mcts_internal::PoolCache>()) {
  if (!options_.IsValid()) {
    throw std::invalid_argument("MCTS requires valid SearchOptions");
  }
}

MCTS::~MCTS() = default;

std::vector<MoveStats> MCTS::Search(const GamePosition& position,
                                    SearchTiming* timing) {
  if (timing) *timing = {};
  if (position.is_terminal()) return {};

  Rng seeder(seed_);
  const std::uint64_t search_seed = seeder.NextU64();
  seed_ = seeder.NextU64();

  // Dispatch to the configured OpenMP parallelization strategy.
  switch (options_.parallel_strategy) {
    case ParallelStrategy::kTree:
      return mcts_internal::SearchTree(position, options_, search_seed,
                                       *pool_cache_, timing);
    case ParallelStrategy::kRoot:
      return mcts_internal::SearchRoot(position, options_, search_seed,
                                       *pool_cache_, timing);
    case ParallelStrategy::kLeaf:
      return mcts_internal::SearchLeaf(position, options_, search_seed,
                                       *pool_cache_, timing);
  }

  return {};
}
