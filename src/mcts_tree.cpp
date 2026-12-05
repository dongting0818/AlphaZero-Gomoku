#include "mcts_internal.h"

#include <omp.h>

#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "omp_sync.h"
#include "rng.h"
#include "rollout.h"

namespace mcts_internal {

namespace {

enum class ExpandState : std::uint8_t {
  kUnexpanded = 0,
  kExpanding = 1,
  kExpanded = 2,
};

// Lock-free shared-tree MCTS node using std::atomic statistics and a CAS-gated
// expansion state to publish `children` and `child_count`.
struct TreeNode {
  TreeNode* parent = nullptr;
  Action action = kNoAction;

  std::atomic<int> visits{0};
  std::atomic<std::int64_t> twice_wins{0};  // win = +2, draw = +1, loss = +0
  std::atomic<int> pending_visits{0};

  std::atomic<ExpandState> expand_state{ExpandState::kUnexpanded};
  std::unique_ptr<TreeNode[]> children;
  int child_count = 0;

  float WinRate() const {
    const int visit_count = visits.load(std::memory_order_relaxed);
    if (visit_count == 0) return 0.0f;

    const std::int64_t score = twice_wins.load(std::memory_order_relaxed);
    return static_cast<float>(score) /
           static_cast<float>(kWinScore * visit_count);
  }
};

// Returns effective visit count used in the UCT exploration term.
float ExplorationCount(int visits, int pending, const SearchOptions& options) {
  switch (options.tree_mode) {
    case TreeMode::kVirtualLoss:
      return static_cast<float>(visits) +
             options.virtual_loss * static_cast<float>(pending);
    case TreeMode::kWuUct:
      return static_cast<float>(visits + pending);
    case TreeMode::kNone:
      break;
  }

  return static_cast<float>(visits);
}

// Returns effective win rate used in the UCT exploitation term.
float ExploitationValue(int visits, std::int64_t twice_wins, int pending,
                        const SearchOptions& options) {
  if (options.tree_mode == TreeMode::kVirtualLoss) {
    const float denom = static_cast<float>(visits) +
                        options.virtual_loss * static_cast<float>(pending);
    if (denom <= 0.0f) return 0.0f;

    return static_cast<float>(twice_wins) /
           (static_cast<float>(kWinScore) * denom);
  }

  if (visits == 0) return 0.0f;

  return static_cast<float>(twice_wins) /
         static_cast<float>(kWinScore * visits);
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
    const int visits = child.visits.load(std::memory_order_relaxed);
    const int pending = child.pending_visits.load(std::memory_order_relaxed);
    const float child_count = ExplorationCount(visits, pending, options);
    if (child_count <= 0.0f) return &child;

    const std::int64_t twice_wins =
        child.twice_wins.load(std::memory_order_relaxed);
    const float exploration =
        options.c_uct * std::sqrt(log_parent_visits / child_count);
    const float uct =
        ExploitationValue(visits, twice_wins, pending, options) + exploration;

    if (uct > best_uct) {
      best_uct = uct;
      best_child = &child;
    }
  }

  return best_child;
}

// Allocates child nodes for all legal moves from `position`.
std::unique_ptr<TreeNode[]> BuildChildren(TreeNode* parent,
                                          const GamePosition& position,
                                          int& out_count) {
  std::array<Action, kActionCount> actions{};
  out_count = position.FillLegalActions(actions);
  if (out_count == 0) return nullptr;

  auto children = std::make_unique<TreeNode[]>(static_cast<size_t>(out_count));
  for (int i = 0; i < out_count; ++i) {
    children[i].parent = parent;
    children[i].action = actions[i];
  }

  return children;
}

// Traverses from `root` to a leaf, atomically marking pending visits on `path`.
TreeNode* Selection(TreeNode* root, GamePosition& sim,
                    const SearchOptions& options,
                    std::vector<TreeNode*>& path) {
  TreeNode* node = root;
  root->pending_visits.fetch_add(1, std::memory_order_relaxed);
  path.push_back(node);

  while (node->expand_state.load(std::memory_order_acquire) ==
         ExpandState::kExpanded) {
    if (node->child_count == 0) break;

    const int visits = node->visits.load(std::memory_order_relaxed);
    const int pending = node->pending_visits.load(std::memory_order_relaxed);
    const float parent_count = ExplorationCount(visits, pending, options);

    TreeNode* child = BestChild(*node, parent_count, options);
    child->pending_visits.fetch_add(1, std::memory_order_relaxed);

    sim.PlayMove(child->action);
    node = child;
    path.push_back(node);
  }

  return node;
}

// Claims expansion via CAS; records a collision if another thread beat us.
TreeNode* Expansion(TreeNode* leaf, GamePosition& sim,
                    std::vector<TreeNode*>& path, SearchTiming& local_timing,
                    SearchTiming* timer_ptr) {
  ExpandState expected = ExpandState::kUnexpanded;
  if (!leaf->expand_state.compare_exchange_strong(
          expected, ExpandState::kExpanding, std::memory_order_acq_rel,
          std::memory_order_acquire)) {
    ++local_timing.collisions;
    return leaf;
  }

  PhaseTimer timer(timer_ptr, &SearchTiming::expansion_ms);
  int count = 0;
  leaf->children = BuildChildren(leaf, sim, count);
  leaf->child_count = count;
  leaf->expand_state.store(ExpandState::kExpanded, std::memory_order_release);
  local_timing.nodes_allocated += count;

  if (count == 0) return leaf;

  TreeNode* child = &leaf->children[0];
  child->pending_visits.fetch_add(1, std::memory_order_relaxed);
  sim.PlayMove(child->action);
  path.push_back(child);

  return child;
}

// Runs a random rollout from `position` and returns the mover's score.
int Simulation(const GamePosition& position, Rng& rng) {
  return Rollout(position, rng);
}

// Atomically propagates `score` back along `path` and clears pending visits.
void Backpropagation(const std::vector<TreeNode*>& path, int score) {
  for (auto it = path.rbegin(); it != path.rend(); ++it) {
    TreeNode& current = **it;
    current.pending_visits.fetch_sub(1, std::memory_order_relaxed);
    current.twice_wins.fetch_add(score, std::memory_order_relaxed);
    current.visits.fetch_add(1, std::memory_order_relaxed);

    score = kWinScore - score;
  }
}

// Executes one full MCTS playout on the lock-free shared tree.
void RunPlayout(TreeNode& root, const GamePosition& position,
                const SearchOptions& options, Rng& rng,
                std::vector<TreeNode*>& path, SearchTiming& local_timing,
                SearchTiming* timer_ptr) {
  GamePosition sim = position;
  path.clear();

  TreeNode* node = nullptr;

  // 1. Selection
  {
    PhaseTimer timer(timer_ptr, &SearchTiming::selection_ms);
    node = Selection(&root, sim, options, path);
  }

  // 2. Expansion
  if (!sim.is_terminal() &&
      node->visits.load(std::memory_order_relaxed) > 0) {
    node = Expansion(node, sim, path, local_timing, timer_ptr);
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
  int total = node.pending_visits.load(std::memory_order_relaxed);
  if (node.expand_state.load(std::memory_order_acquire) ==
      ExpandState::kExpanded) {
    for (int i = 0; i < node.child_count; ++i) {
      total += CountPending(node.children[i]);
    }
  }
  return total;
}
#endif

}  // namespace

std::vector<MoveStats> SearchTree(const GamePosition& position,
                                  const SearchOptions& options,
                                  std::uint64_t seed, SearchTiming* timing) {
  // Expand the root before starting parallel playouts.
  TreeNode root;
  std::int64_t root_nodes = 1;

  {
    PhaseTimer timer(timing, &SearchTiming::expansion_ms);
    int count = 0;
    root.children = BuildChildren(&root, position, count);
    root.child_count = count;
    root.expand_state.store(ExpandState::kExpanded, std::memory_order_release);
    root_nodes += count;
  }

  const int num_threads = options.threads;
  const Clock::time_point deadline =
      Clock::now() + std::chrono::milliseconds(options.think_time_ms);

  std::vector<SearchTiming> worker_timings(static_cast<size_t>(num_threads));
  TeamSync sync;
  sync.Fork();

#pragma omp parallel num_threads(num_threads)
  {
    sync.Enter();

    const int worker_id = omp_get_thread_num();
    Rng rng(DeriveWorkerSeed(seed, worker_id));
    SearchTiming& local_timing = worker_timings[static_cast<size_t>(worker_id)];
    SearchTiming* timer_ptr = timing ? &local_timing : nullptr;

    std::vector<TreeNode*> path;
    path.reserve(kActionCount);

    if (options.search_limit == SearchLimit::kThinkTime) {
      while (Clock::now() < deadline) {
        RunPlayout(root, position, options, rng, path, local_timing, timer_ptr);
      }
    } else {
#pragma omp for schedule(dynamic) nowait
      for (int i = 0; i < options.playouts; ++i) {
        RunPlayout(root, position, options, rng, path, local_timing, timer_ptr);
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
  stats.reserve(static_cast<size_t>(root.child_count));

  for (int i = 0; i < root.child_count; ++i) {
    const TreeNode& child = root.children[i];
    stats.push_back({child.action,
                     child.visits.load(std::memory_order_relaxed),
                     child.WinRate()});
  }

  return stats;
}

}  // namespace mcts_internal
