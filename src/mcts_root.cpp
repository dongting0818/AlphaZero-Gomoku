#include "mcts_internal.h"

#include <omp.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "omp_sync.h"
#include "rng.h"
#include "rollout.h"

namespace mcts_internal {

std::vector<MoveStats> SearchRoot(const GamePosition& position,
                                  const SearchOptions& options,
                                  std::uint64_t seed, PoolCache& pool_cache,
                                  SearchTiming* timing) {
  const int num_threads = options.threads;
  const Clock::time_point deadline =
      Clock::now() + std::chrono::milliseconds(options.think_time_ms);

  if (pool_cache.seq_pools.size() < static_cast<std::size_t>(num_threads)) {
    pool_cache.seq_pools.resize(static_cast<std::size_t>(num_threads));
  }

  std::array<Action, kActionCount> legal_actions{};
  const int num_actions = position.FillLegalActions(legal_actions);

  struct WorkerOutput {
    std::vector<int> visits;
    std::vector<std::int64_t> twice_wins;
    SearchTiming timing;
  };
  std::vector<WorkerOutput> outputs(static_cast<std::size_t>(num_threads));

  const int base_playouts = options.playouts / num_threads;
  const int extra_playouts = options.playouts % num_threads;

  TeamSync sync;
  sync.Fork();

  // Each thread builds an independent lock-free tree using its reusable pool.
#pragma omp parallel num_threads(num_threads)
  {
    sync.Enter();

    const int worker_id = omp_get_thread_num();
    Rng rng(DeriveWorkerSeed(seed, worker_id));
    auto& pool = pool_cache.seq_pools[static_cast<std::size_t>(worker_id)];
    pool.Reset();

    // Accumulate timing on the thread stack to avoid false sharing in the loop.
    SearchTiming local_timing{};
    SearchTiming* timer_ptr = timing ? &local_timing : nullptr;

    mcts_seq::TreeNode root;
    std::int64_t node_count = 1;

    {
      PhaseTimer timer(timer_ptr, &SearchTiming::expansion_ms);
      node_count += mcts_seq::ExpandChildren(&root, position, pool);
    }

    const int quota = base_playouts + (worker_id < extra_playouts ? 1 : 0);
    std::int64_t playouts = 0;
    auto has_budget = [&] {
      if (options.search_limit == SearchLimit::kThinkTime) {
        return Clock::now() < deadline;
      }
      return playouts < quota;
    };

    while (has_budget()) {
      GamePosition sim = position;
      mcts_seq::TreeNode* node = nullptr;

      // 1. Selection
      {
        PhaseTimer timer(timer_ptr, &SearchTiming::selection_ms);
        node = mcts_seq::Selection(&root, sim, options.c_uct);
      }

      // 2. Expansion
      if (!sim.is_terminal() && node->visits > 0) {
        PhaseTimer timer(timer_ptr, &SearchTiming::expansion_ms);
        node = mcts_seq::Expansion(node, sim, pool, node_count);
      }

      // 3. Simulation
      int rollout_score = 0;
      {
        PhaseTimer timer(timer_ptr, &SearchTiming::rollout_ms);
        rollout_score = mcts_seq::Simulation(sim, rng);
      }

      // 4. Backpropagation
      {
        PhaseTimer timer(timer_ptr, &SearchTiming::backup_ms);
        mcts_seq::Backpropagation(node, kWinScore - rollout_score);
      }

      ++playouts;
    }

    local_timing.playouts = playouts;
    local_timing.nodes_allocated = node_count;

    WorkerOutput& out = outputs[static_cast<std::size_t>(worker_id)];
    out.timing = local_timing;
    out.visits.resize(static_cast<std::size_t>(num_actions), 0);
    out.twice_wins.resize(static_cast<std::size_t>(num_actions), 0);
    for (int i = 0; i < num_actions; ++i) {
      out.visits[static_cast<std::size_t>(i)] = root.children[i].visits;
      out.twice_wins[static_cast<std::size_t>(i)] = root.children[i].twice_wins;
    }

    sync.Leave();
  }
  sync.Join();

  // Merge root statistics across all independent worker trees.
  std::vector<MoveStats> merged(static_cast<std::size_t>(num_actions));
  std::vector<std::int64_t> total_twice_wins(
      static_cast<std::size_t>(num_actions), 0);

  for (int i = 0; i < num_actions; ++i) {
    merged[static_cast<std::size_t>(i)].action = legal_actions[i];
  }

  for (const WorkerOutput& out : outputs) {
    if (timing) *timing += out.timing;

    for (int i = 0; i < num_actions; ++i) {
      const auto idx = static_cast<std::size_t>(i);
      merged[idx].visits += out.visits[idx];
      total_twice_wins[idx] += out.twice_wins[idx];
    }
  }

  for (int i = 0; i < num_actions; ++i) {
    const auto idx = static_cast<std::size_t>(i);
    if (merged[idx].visits > 0) {
      merged[idx].win_rate =
          static_cast<float>(total_twice_wins[idx]) /
          static_cast<float>(kWinScore * merged[idx].visits);
    }
  }

  return merged;
}

}  // namespace mcts_internal
