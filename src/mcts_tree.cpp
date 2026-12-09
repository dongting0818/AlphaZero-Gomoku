#include "mcts_internal.h"

#include <omp.h>

#include <array>
#include <atomic>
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

enum class ExpandState : std::uint8_t {
  kUnexpanded = 0,
  kExpanding = 1,
  kExpanded = 2,
};

constexpr int kPendingBits = 14;
constexpr int kVisitsBits = 25;
constexpr int kTwiceWinsBits = 25;
static_assert(kPendingBits + kVisitsBits + kTwiceWinsBits == 64,
              "Packed node stats must fill 64 bits");

constexpr int kVisitsShift = kPendingBits;
constexpr int kTwiceWinsShift = kPendingBits + kVisitsBits;

constexpr std::uint64_t kPendingMask = (1ULL << kPendingBits) - 1;
constexpr std::uint64_t kVisitsMask = (1ULL << kVisitsBits) - 1;
constexpr std::uint64_t kTwiceWinsMask = (1ULL << kTwiceWinsBits) - 1;

constexpr std::uint64_t kPendingUnit = 1ULL;
constexpr std::uint64_t kVisitsUnit = 1ULL << kVisitsShift;
constexpr std::uint64_t kTwiceWinsUnit = 1ULL << kTwiceWinsShift;

struct NodeStats {
  int visits = 0;
  int twice_wins = 0;  // win = +2, draw = +1, loss = +0
  int pending = 0;
};

// Lock-free pooled shared-tree node packing visits, twice_wins, and
// pending_visits into one 64-bit atomic to halve atomic RMWs and stay 32 B.
struct alignas(32) TreeNode {
  TreeNode* children = nullptr;
  std::atomic<std::uint64_t> stats{0};

  std::int16_t action = static_cast<std::int16_t>(kNoAction);
  std::int16_t child_count = 0;
  std::atomic<ExpandState> expand_state{ExpandState::kUnexpanded};

  // Initializes node fields when reusing a pooled slot across searches.
  void Reset(Action move) {
    children = nullptr;
    stats.store(0, std::memory_order_relaxed);
    action = static_cast<std::int16_t>(move);
    child_count = 0;
    expand_state.store(ExpandState::kUnexpanded, std::memory_order_relaxed);
  }

  static NodeStats Unpack(std::uint64_t packed) {
    return {static_cast<int>((packed >> kVisitsShift) & kVisitsMask),
            static_cast<int>((packed >> kTwiceWinsShift) & kTwiceWinsMask),
            static_cast<int>(packed & kPendingMask)};
  }

  NodeStats LoadStats() const {
    return Unpack(stats.load(std::memory_order_relaxed));
  }

  void AddPending() {
    const std::uint64_t prev =
        stats.fetch_add(kPendingUnit, std::memory_order_relaxed);
    assert((prev & kPendingMask) < kPendingMask);
    (void)prev;
  }

  void AddVisit() {
    const std::uint64_t prev =
        stats.fetch_add(kVisitsUnit, std::memory_order_relaxed);
    assert(((prev >> kVisitsShift) & kVisitsMask) < kVisitsMask);
    (void)prev;
  }

  // Atomically applies visits += 1, twice_wins += score, and pending -= 1.
  void FinishPlayout(int score) {
    assert(score >= 0 && score <= kWinScore);
    const std::uint64_t delta =
        (static_cast<std::uint64_t>(score) * kTwiceWinsUnit) + kVisitsUnit -
        kPendingUnit;
    const std::uint64_t prev = stats.fetch_add(delta, std::memory_order_relaxed);
    assert((prev & kPendingMask) > 0);
    assert(((prev >> kVisitsShift) & kVisitsMask) < kVisitsMask);
    assert(((prev >> kTwiceWinsShift) & kTwiceWinsMask) +
               static_cast<std::uint64_t>(score) <=
           kTwiceWinsMask);
    (void)prev;
  }

  float WinRate() const {
    const NodeStats s = LoadStats();
    if (s.visits == 0) return 0.0f;

    return static_cast<float>(s.twice_wins) /
           static_cast<float>(kWinScore * s.visits);
  }
};

static_assert(sizeof(TreeNode) == 32, "TreeNode should stay compact at 32 B");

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
    const NodeStats s = child.LoadStats();
    const float child_count = ExplorationCount(s.visits, s.pending, options);
    if (child_count <= 0.0f) return &child;

    const float exploration =
        options.c_uct * std::sqrt(log_parent_visits / child_count);
    const float uct =
        ExploitationValue(s.visits, s.twice_wins, s.pending, options) +
        exploration;

    if (uct > best_uct) {
      best_uct = uct;
      best_child = &child;
    }
  }

  return best_child;
}

// Allocates child nodes from `pool` and initializes them with `actions`.
TreeNode* BuildChildren(const Action* actions, int count,
                        NodePool<TreeNode>& pool) {
  if (count == 0) return nullptr;

  TreeNode* children = pool.AllocateArray(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    children[i].Reset(actions[i]);
  }

  return children;
}

// Traverses from `root` to a leaf, marking pending visits on depth >= 1 nodes
// (skipping `root` to avoid unnecessary atomic contention on the hottest node).
TreeNode* Selection(TreeNode* root, GamePosition& sim,
                    const SearchOptions& options,
                    std::vector<TreeNode*>& path) {
  TreeNode* node = root;

  while (node->expand_state.load(std::memory_order_acquire) ==
         ExpandState::kExpanded) {
    if (node->child_count == 0) break;

    const NodeStats s = node->LoadStats();
    const float parent_count = ExplorationCount(s.visits, s.pending, options);

    TreeNode* child = BestChild(*node, parent_count, options);
    child->AddPending();

    sim.PlayMove(child->action);
    node = child;
    path.push_back(node);
  }

  return node;
}

// Claims expansion via CAS before allocating from the thread-local pool so
// colliding threads skip both move generation and pool allocation.
TreeNode* Expansion(TreeNode* leaf, GamePosition& sim,
                    std::vector<TreeNode*>& path, NodePool<TreeNode>& pool,
                    SearchTiming& local_timing, SearchTiming* timer_ptr) {
  ExpandState expected = ExpandState::kUnexpanded;
  if (!leaf->expand_state.compare_exchange_strong(
          expected, ExpandState::kExpanding, std::memory_order_acq_rel,
          std::memory_order_acquire)) {
    ++local_timing.collisions;
    return leaf;
  }

  PhaseTimer timer(timer_ptr, &SearchTiming::expansion_ms);
  std::array<Action, kActionCount> actions{};
  const int count = sim.FillLegalActions(actions);
  leaf->children = BuildChildren(actions.data(), count, pool);
  leaf->child_count = static_cast<std::int16_t>(count);
  leaf->expand_state.store(ExpandState::kExpanded, std::memory_order_release);
  local_timing.nodes_allocated += count;

  if (count == 0) return leaf;

  TreeNode* child = &leaf->children[0];
  child->AddPending();
  sim.PlayMove(child->action);
  path.push_back(child);

  return child;
}

// Runs a random rollout from `position` and returns the mover's score.
int Simulation(const GamePosition& position, Rng& rng) {
  return Rollout(position, rng);
}

// Propagates `score` back along `path` with one atomic RMW per node.
void Backpropagation(TreeNode& root, const std::vector<TreeNode*>& path,
                     int score) {
  for (auto it = path.rbegin(); it != path.rend(); ++it) {
    (**it).FinishPlayout(score);
    score = kWinScore - score;
  }

  root.AddVisit();
}

// Executes one full MCTS playout on the lock-free pooled tree.
void RunPlayout(TreeNode& root, const GamePosition& position,
                const SearchOptions& options, Rng& rng,
                std::vector<TreeNode*>& path, NodePool<TreeNode>& pool,
                SearchTiming& local_timing, SearchTiming* timer_ptr) {
  GamePosition sim = position;
  path.clear();

  TreeNode* node = nullptr;

  // 1. Selection
  {
    PhaseTimer timer(timer_ptr, &SearchTiming::selection_ms);
    node = Selection(&root, sim, options, path);
  }

  // 2. Expansion
  if (!sim.is_terminal() && node->LoadStats().visits > 0) {
    node = Expansion(node, sim, path, pool, local_timing, timer_ptr);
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
    Backpropagation(root, path, kWinScore - rollout_score);
  }

  ++local_timing.playouts;
}

#ifndef NDEBUG
int CountPending(const TreeNode& node) {
  int total = node.LoadStats().pending;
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
    root.children = BuildChildren(actions.data(), count, pools[0]);
    root.child_count = static_cast<std::int16_t>(count);
    root.expand_state.store(ExpandState::kExpanded, std::memory_order_release);
    root_nodes += count;
  }

  const Clock::time_point deadline =
      Clock::now() + std::chrono::milliseconds(options.think_time_ms);

  std::vector<SearchTiming> worker_timings(
      static_cast<std::size_t>(num_threads));
  TeamSync sync;
  sync.Fork();

#pragma omp parallel num_threads(num_threads)
  {
    sync.Enter();

    const int worker_id = omp_get_thread_num();
    Rng rng(DeriveWorkerSeed(seed, worker_id));
    NodePool<TreeNode>& pool = pools[static_cast<std::size_t>(worker_id)];

    // Accumulate timing on the thread stack to avoid false sharing in the loop.
    SearchTiming local_timing{};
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

    worker_timings[static_cast<std::size_t>(worker_id)] = local_timing;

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
    stats.push_back(
        {child.action, child.LoadStats().visits, child.WinRate()});
  }

  return stats;
}

}  // namespace mcts_internal
