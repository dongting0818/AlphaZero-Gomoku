#include "mcts_internal.h"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "omp_sync.h"
#include "rng.h"
#include "rollout.h"

namespace mcts_internal {

std::vector<MoveStats> SearchLeaf(const GamePosition& position,
                                  const SearchOptions& options,
                                  std::uint64_t seed, PoolCache& pool_cache,
                                  SearchTiming* timing) {
  if (pool_cache.seq_pools.empty()) {
    pool_cache.seq_pools.resize(1);
  }
  auto& pool = pool_cache.seq_pools[0];
  pool.Reset();

  // Expand the root before starting playout batches.
  mcts_seq::TreeNode root;
  std::int64_t node_count = 1;

  {
    PhaseTimer timer(timing, &SearchTiming::expansion_ms);
    node_count += mcts_seq::ExpandChildren(&root, position, pool);
  }

  const int num_threads = options.threads;
  const Clock::time_point deadline =
      Clock::now() + std::chrono::milliseconds(options.think_time_ms);

  std::int64_t playouts = 0;
  GamePosition sim;
  mcts_seq::TreeNode* leaf = nullptr;
  int batch = 0;
  int batch_score = 0;
  Clock::time_point rollout_start{};

  TeamSync sync;
  sync.Fork();

  // Keep one persistent parallel team to avoid repeated fork/join per batch.
#pragma omp parallel num_threads(num_threads)
  {
    sync.Enter();

    const int worker_id = omp_get_thread_num();
    Rng rng(DeriveWorkerSeed(seed, worker_id));

    while (true) {
      // 4. Backpropagation (previous batch) + 1. Selection & 2. Expansion
      // Merged into one single region to avoid an extra barrier per batch.
#pragma omp single
      {
        if (leaf != nullptr) {
          if (timing) {
            const auto elapsed = std::chrono::duration<double, std::milli>(
                Clock::now() - rollout_start);
            timing->rollout_ms += elapsed.count();
          }

          {
            PhaseTimer timer(timing, &SearchTiming::backup_ms);
            mcts_seq::Backpropagation(leaf, batch_score, batch);
          }

          playouts += batch;
        }

        if (options.search_limit == SearchLimit::kThinkTime) {
          batch = (Clock::now() < deadline) ? num_threads : 0;
        } else {
          const std::int64_t remaining = options.playouts - playouts;
          batch = remaining > 0
                      ? static_cast<int>(
                            std::min<std::int64_t>(num_threads, remaining))
                      : 0;
        }

        if (batch > 0) {
          sim = position;

          {
            PhaseTimer timer(timing, &SearchTiming::selection_ms);
            leaf = mcts_seq::Selection(&root, sim, options.c_uct);
          }

          if (!sim.is_terminal() && leaf->visits > 0) {
            PhaseTimer timer(timing, &SearchTiming::expansion_ms);
            leaf = mcts_seq::Expansion(leaf, sim, pool, node_count);
          }

          batch_score = 0;
          if (timing) {
            rollout_start = Clock::now();
          }
        }
      }

      if (batch == 0) break;

      // 3. Simulation (parallel rollout batch reduced across the team)
#pragma omp for schedule(static, 1) reduction(+ : batch_score)
      for (int i = 0; i < batch; ++i) {
        batch_score += kWinScore - mcts_seq::Simulation(sim, rng);
      }
    }

    sync.Leave();
  }
  sync.Join();

  if (timing) {
    timing->playouts = playouts;
    timing->nodes_allocated = node_count;
  }

  // Collect visit counts and win rates for all root candidate moves.
  std::vector<MoveStats> stats;
  stats.reserve(static_cast<std::size_t>(root.child_count));

  for (int i = 0; i < root.child_count; ++i) {
    const mcts_seq::TreeNode& child = root.children[i];
    stats.push_back({child.action, child.visits, child.WinRate()});
  }

  return stats;
}

}  // namespace mcts_internal
