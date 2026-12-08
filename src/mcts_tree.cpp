#include "mcts_internal.h"

#include <omp.h>

#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "node_pool.h"
#include "omp_sync.h"
#include "rng.h"
#include "rollout.h"

namespace mcts_internal {

namespace {

// Shared-tree MCTS node protected by a per-node OpenMP lock, tracking in-flight
// `pending_visits` for Virtual Loss / WU-UCT exploration.
struct TreeNode {
  TreeNode* parent = nullptr;
  Action action = kNoAction;
  int visits = 0;
  std::int64_t twice_wins = 0;  // win = +2, draw = +1, loss = +0
  int pending_visits = 0;

  OmpNodeLock lock;
  TreeNode* children = nullptr;
  int child_count = 0;

  // Initializes node fields when reusing a pooled slot across searches.
  void Reset(TreeNode* parent_node, Action move) {
    parent = parent_node;
    action = move;
    visits = 0;
    twice_wins = 0;
    pending_visits = 0;
    children = nullptr;
    child_count = 0;
  }

  // Node statistics are guarded by the parent's lock (or own lock for root).
  OmpNodeLock& stats_lock() { return parent ? parent->lock : lock; }

  float WinRate() const {
    if (visits == 0) return 0.0f;

    return static_cast<float>(twice_wins) /
           static_cast<float>(kWinScore * visits);
  }
};

// Returns effective visit count used in the UCT exploration term.
float ExplorationCount(const TreeNode& node, const SearchOptions& options) {
  switch (options.tree_mode) {
    case TreeMode::kVirtualLoss:
      return static_cast<float>(node.visits) +
             options.virtual_loss * static_cast<float>(node.pending_visits);
    case TreeMode::kWuUct:
      return static_cast<float>(node.visits + node.pending_visits);
    case TreeMode::kNone:
      break;
  }

  return static_cast<float>(node.visits);
}

// Returns effective win rate used in the UCT exploitation term.
float ExploitationValue(const TreeNode& node, const SearchOptions& options) {
  if (options.tree_mode == TreeMode::kVirtualLoss) {
    const float denom =
        static_cast<float>(node.visits) +
        options.virtual_loss * static_cast<float>(node.pending_visits);
    if (denom <= 0.0f) return 0.0f;

    return static_cast<float>(node.twice_wins) /
           (static_cast<float>(kWinScore) * denom);
  }

  return node.WinRate();
}

// Picks the child with the highest UCT value under the current tree mode.
TreeNode* BestChild(TreeNode& node, float parent_count,
                    const SearchOptions& options) {
  assert(node.child_count > 0);

  TreeNode* best_child = &node.children[0];
  float best_uct = -std::numeric_limits<float>::infinity();
  const float log_parent_visits =
      parent_count > 1.0f ? std::log(parent_count) : 0.0f;

  for (int i = 0; i < node.child_count; ++i) {
    TreeNode& child = node.children[i];
    const float child_count = ExplorationCount(child, options);
    if (child_count <= 0.0f) return &child;

    const float exploration =
        options.c_uct * std::sqrt(log_parent_visits / child_count);
    const float uct = ExploitationValue(child, options) + exploration;

    if (uct > best_uct) {
      best_uct = uct;
      best_child = &child;
    }
  }

  return best_child;
}

// Allocates child nodes from `pool` and initializes them with `actions`.
TreeNode* BuildChildren(TreeNode* parent, const Action* actions, int count,
                        NodePool<TreeNode>& pool) {
  if (count == 0) return nullptr;

  TreeNode* children = pool.AllocateArray(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    children[i].Reset(parent, actions[i]);
  }

  return children;
}

// Traverses from `root` to a leaf, marking pending visits along `path`.
TreeNode* Selection(TreeNode* root, GamePosition& sim,
                    const SearchOptions& options, std::vector<TreeNode*>& path,
                    bool& should_expand) {
  TreeNode* node = root;
  path.push_back(node);

  // Acquire root lock once for both root pending update and first child pick.
  float parent_count = 0.0f;
  TreeNode* child = nullptr;
  {
    OmpLockGuard guard(root->lock);
    parent_count = ExplorationCount(*root, options);
    ++root->pending_visits;

    if (root->child_count > 0) {
      child = BestChild(*root, parent_count, options);
      parent_count = ExplorationCount(*child, options);
      should_expand = (child->visits > 0);
      ++child->pending_visits;
    }
  }

  if (!child) return node;

  sim.PlayMove(child->action);
  node = child;
  path.push_back(node);

  while (true) {
    TreeNode* next = nullptr;
    {
      OmpLockGuard guard(node->lock);
      if (node->child_count == 0) break;

      next = BestChild(*node, parent_count, options);
      parent_count = ExplorationCount(*next, options);
      should_expand = (next->visits > 0);
      ++next->pending_visits;
    }

    sim.PlayMove(next->action);
    node = next;
    path.push_back(node);
  }

  return node;
}

// Computes legal moves outside the lock, then allocates from `pool` under lock
// only if no other thread has expanded `leaf` yet.
TreeNode* Expansion(TreeNode* leaf, GamePosition& sim,
                    std::vector<TreeNode*>& path, NodePool<TreeNode>& pool,
                    SearchTiming& local_timing) {
  std::array<Action, kActionCount> actions{};
  const int count = sim.FillLegalActions(actions);
  if (count == 0) return leaf;

  OmpLockGuard guard(leaf->lock);
  if (leaf->child_count > 0) {
    ++local_timing.collisions;
    return leaf;
  }

  leaf->children = BuildChildren(leaf, actions.data(), count, pool);
  leaf->child_count = count;
  local_timing.nodes_allocated += count;

  TreeNode* child = &leaf->children[0];
  ++child->pending_visits;
  sim.PlayMove(child->action);
  path.push_back(child);

  return child;
}

// Runs a random rollout from `position` and returns the mover's score.
int Simulation(const GamePosition& position, Rng& rng) {
  return Rollout(position, rng);
}

// Propagates `score` back along `path` and clears pending visits.
void Backpropagation(const std::vector<TreeNode*>& path, int score) {
  for (auto it = path.rbegin(); it != path.rend(); ++it) {
    TreeNode& current = **it;
    {
      OmpLockGuard guard(current.stats_lock());
      --current.pending_visits;
      ++current.visits;
      current.twice_wins += score;
    }

    score = kWinScore - score;
  }
}

// Executes one full MCTS playout on the shared locked tree.
void RunPlayout(TreeNode& root, const GamePosition& position,
                const SearchOptions& options, Rng& rng,
                std::vector<TreeNode*>& path, NodePool<TreeNode>& pool,
                SearchTiming& local_timing, SearchTiming* timer_ptr) {
  GamePosition sim = position;
  path.clear();

  TreeNode* node = nullptr;
  bool should_expand = false;

  // 1. Selection
  {
    PhaseTimer timer(timer_ptr, &SearchTiming::selection_ms);
    node = Selection(&root, sim, options, path, should_expand);
  }

  // 2. Expansion
  if (!sim.is_terminal() && should_expand) {
    PhaseTimer timer(timer_ptr, &SearchTiming::expansion_ms);
    node = Expansion(node, sim, path, pool, local_timing);
  }

  // 3. Simulation
  int rollout_score = 0;
  {
    PhaseTimer timer(timer_ptr, &SearchTiming::rollout_ms);
    rollout_score = Simulation(sim, rng);
  }

  // 4. Backpropagation (flip perspective to the player who moved into `node`)
  {
    PhaseTimer timer(timer_ptr, &SearchTiming::backup_ms);
    Backpropagation(path, kWinScore - rollout_score);
  }

  ++local_timing.playouts;
}

#ifndef NDEBUG
int CountPending(const TreeNode& node) {
  int total = node.pending_visits;
  for (int i = 0; i < node.child_count; ++i) {
    total += CountPending(node.children[i]);
  }
  return total;
}
#endif

}  // namespace

// Owns per-thread node pools for Tree parallelization across Search() calls.
struct TreePoolCache {
  std::vector<NodePool<TreeNode>> pools;
};

void DestroyTreePoolCache(TreePoolCache* cache) { delete cache; }

std::vector<MoveStats> SearchTree(const GamePosition& position,
                                  const SearchOptions& options,
                                  std::uint64_t seed, PoolCache& pool_cache,
                                  SearchTiming* timing) {
  const int num_threads = options.threads;

  // Reuse per-thread pools across searches, rewinding cursors before each move.
  if (!pool_cache.tree_pools) {
    pool_cache.tree_pools.reset(new TreePoolCache());
  }
  auto& pools = pool_cache.tree_pools->pools;
  if (pools.size() < static_cast<std::size_t>(num_threads)) {
    pools.resize(static_cast<std::size_t>(num_threads));
  }
  for (int i = 0; i < num_threads; ++i) {
    pools[static_cast<std::size_t>(i)].Reset();
  }

  // Expand the root before starting parallel playouts.
  TreeNode root;
  std::int64_t root_nodes = 1;

  {
    PhaseTimer timer(timing, &SearchTiming::expansion_ms);
    std::array<Action, kActionCount> actions{};
    const int count = position.FillLegalActions(actions);
    root.children = BuildChildren(&root, actions.data(), count, pools[0]);
    root.child_count = count;
    root_nodes += count;
  }

  const Clock::time_point deadline =
      Clock::now() + std::chrono::milliseconds(options.think_time_ms);

  std::vector<SearchTiming> worker_timings(static_cast<std::size_t>(num_threads));
  TeamSync sync;
  sync.Fork();

#pragma omp parallel num_threads(num_threads)
  {
    sync.Enter();

    const int worker_id = omp_get_thread_num();
    Rng rng(DeriveWorkerSeed(seed, worker_id));
    NodePool<TreeNode>& pool = pools[static_cast<std::size_t>(worker_id)];
    SearchTiming& local_timing =
        worker_timings[static_cast<std::size_t>(worker_id)];
    SearchTiming* timer_ptr = timing ? &local_timing : nullptr;

    std::vector<TreeNode*> path;
    path.reserve(kActionCount);

    if (options.search_limit == SearchLimit::kThinkTime) {
      while (Clock::now() < deadline) {
        RunPlayout(root, position, options, rng, path, pool, local_timing,
                   timer_ptr);
      }
    } else {
#pragma omp for schedule(dynamic) nowait
      for (int i = 0; i < options.playouts; ++i) {
        RunPlayout(root, position, options, rng, path, pool, local_timing,
                   timer_ptr);
      }
    }

    sync.Leave();
  }
  sync.Join();

  assert(CountPending(root) == 0);

  if (timing) {
    timing->nodes_allocated += root_nodes;
    for (const SearchTiming& t : worker_timings) {
      *timing += t;
    }
  }

  // Collect visit counts and win rates for all root candidate moves.
  std::vector<MoveStats> stats;
  stats.reserve(static_cast<std::size_t>(root.child_count));

  for (int i = 0; i < root.child_count; ++i) {
    const TreeNode& child = root.children[i];
    stats.push_back({child.action, child.visits, child.WinRate()});
  }

  return stats;
}

}  // namespace mcts_internal
