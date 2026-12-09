#include "mcts.h"

#include <omp.h>

#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "inference_queue.h"
#include "node_pool.h"
#include "omp_sync.h"

namespace {

using Clock = std::chrono::steady_clock;

constexpr Action kNoAction = -1;
constexpr int kValueScale = 4096;

constexpr int kPendingBits = 12;
constexpr int kVisitsBits = 20;
constexpr int kValueBits = 32;
static_assert(kPendingBits + kVisitsBits + kValueBits == 64,
              "Packed node stats must fill 64 bits");

constexpr int kVisitsShift = kPendingBits;
constexpr int kValueShift = kPendingBits + kVisitsBits;

constexpr std::uint64_t kPendingMask = (1ULL << kPendingBits) - 1;
constexpr std::uint64_t kVisitsMask = (1ULL << kVisitsBits) - 1;

constexpr std::uint64_t kPendingUnit = 1ULL;
constexpr std::uint64_t kVisitsUnit = 1ULL << kVisitsShift;

// Scoped timer that accumulates elapsed milliseconds into a SearchTiming field.
class PhaseTimer {
 public:
  PhaseTimer(SearchTiming* timing, double SearchTiming::*field)
      : elapsed_ms_(timing ? &(timing->*field) : nullptr) {
    if (elapsed_ms_) start_ = Clock::now();
  }

  ~PhaseTimer() {
    if (elapsed_ms_) {
      *elapsed_ms_ +=
          std::chrono::duration<double, std::milli>(Clock::now() - start_)
              .count();
    }
  }

 private:
  double* elapsed_ms_;
  Clock::time_point start_;
};

enum class ExpandState : std::uint8_t {
  kUnexpanded = 0,
  kExpanding = 1,
  kExpanded = 2,
};

struct NodeStats {
  int visits = 0;
  std::int32_t scaled_value_sum = 0;
  int pending = 0;
};

// Lock-free pooled shared-tree node packing scaled_value_sum, visits, and
// pending_visits into one 64-bit atomic to halve atomic RMWs and stay 32 B.
struct alignas(32) TreeNode {
  TreeNode* children = nullptr;
  std::atomic<std::uint64_t> stats{0};

  float prior = 0.0f;
  std::int16_t action = static_cast<std::int16_t>(kNoAction);
  std::int16_t child_count = 0;
  std::atomic<ExpandState> expand_state{ExpandState::kUnexpanded};

  // Initializes node fields when reusing a pooled slot across searches.
  void Reset(Action move, float move_prior) {
    children = nullptr;
    stats.store(0, std::memory_order_relaxed);
    prior = move_prior;
    action = static_cast<std::int16_t>(move);
    child_count = 0;
    expand_state.store(ExpandState::kUnexpanded, std::memory_order_relaxed);
  }

  static NodeStats Unpack(std::uint64_t packed) {
    return {static_cast<int>((packed >> kVisitsShift) & kVisitsMask),
            static_cast<std::int32_t>(packed >> kValueShift),
            static_cast<int>(packed & kPendingMask)};
  }

  NodeStats LoadStats() const {
    return Unpack(stats.load(std::memory_order_relaxed));
  }

  int AddPending() {
    const std::uint64_t prev =
        stats.fetch_add(kPendingUnit, std::memory_order_relaxed);
    const int prev_pending = static_cast<int>(prev & kPendingMask);
    assert(prev_pending < static_cast<int>(kPendingMask));
    return prev_pending;
  }

  void AddVisit() {
    const std::uint64_t prev =
        stats.fetch_add(kVisitsUnit, std::memory_order_relaxed);
    assert(((prev >> kVisitsShift) & kVisitsMask) < kVisitsMask);
    (void)prev;
  }

  // Atomically applies visits += 1, scaled_value_sum += scaled, pending -= 1.
  void FinishPlayout(float value) {
    const auto scaled = static_cast<std::int32_t>(
        std::llround(static_cast<double>(value) * kValueScale));
    const std::uint64_t delta =
        (static_cast<std::uint64_t>(static_cast<std::uint32_t>(scaled))
         << kValueShift) +
        kVisitsUnit - kPendingUnit;
    const std::uint64_t prev = stats.fetch_add(delta, std::memory_order_relaxed);
    assert((prev & kPendingMask) > 0);
    assert(((prev >> kVisitsShift) & kVisitsMask) < kVisitsMask);
    const auto prev_sum = static_cast<std::int32_t>(prev >> kValueShift);
    const std::int64_t next_sum = static_cast<std::int64_t>(prev_sum) + scaled;
    assert(next_sum >= std::numeric_limits<std::int32_t>::min() &&
           next_sum <= std::numeric_limits<std::int32_t>::max());
    (void)next_sum;
  }

  float MeanValue() const {
    const NodeStats s = LoadStats();
    if (s.visits == 0) return 0.0f;

    return static_cast<float>(static_cast<double>(s.scaled_value_sum) /
                              (static_cast<double>(kValueScale) * s.visits));
  }
};

static_assert(sizeof(TreeNode) == 32, "TreeNode should stay compact at 32 B");

// Returns effective visit count used in the PUCT exploration term.
float ExplorationCount(int visits, int pending, const SearchOptions& options) {
  switch (options.tree_mode) {
    case TreeMode::kVirtualLoss:
      return static_cast<float>(visits) +
             options.virtual_loss * static_cast<float>(pending);
    case TreeMode::kWuPuct:
      return static_cast<float>(visits + pending);
    case TreeMode::kNone:
      break;
  }

  return static_cast<float>(visits);
}

// Returns effective mean value used in the PUCT exploitation term.
float ExploitationValue(int visits, std::int64_t scaled_sum, int pending,
                        const SearchOptions& options) {
  const double value_sum =
      static_cast<double>(scaled_sum) / static_cast<double>(kValueScale);

  if (options.tree_mode == TreeMode::kVirtualLoss) {
    const double loss =
        static_cast<double>(options.virtual_loss) * static_cast<double>(pending);
    const double denom = static_cast<double>(visits) + loss;
    return denom > 0.0 ? static_cast<float>((value_sum - loss) / denom) : 0.0f;
  }

  return visits > 0 ? static_cast<float>(value_sum / visits) : 0.0f;
}

// Picks the child with the highest PUCT score (Q + U) under the active mode.
TreeNode* BestChild(TreeNode& node, float parent_count,
                    const SearchOptions& options) {
  assert(node.child_count > 0);

  TreeNode* best_child = &node.children[0];
  float best_puct = -std::numeric_limits<float>::infinity();
  const float exploration_factor = options.c_puct * std::sqrt(parent_count);

  for (int i = 0; i < node.child_count; ++i) {
    TreeNode& child = node.children[i];
    const NodeStats s = child.LoadStats();

    const float u_value =
        exploration_factor * child.prior /
        (1.0f + ExplorationCount(s.visits, s.pending, options));
    const float puct =
        ExploitationValue(s.visits, s.scaled_value_sum, s.pending, options) +
        u_value;

    if (puct > best_puct) {
      best_puct = puct;
      best_child = &child;
    }
  }

  return best_child;
}

// Allocates child nodes from `pool` with normalized policy priors.
TreeNode* BuildChildren(const Action* actions, int count,
                        const Evaluation& evaluation,
                        NodePool<TreeNode>& pool) {
  if (count == 0) return nullptr;

  double policy_sum = 0.0;
  for (int i = 0; i < count; ++i) {
    policy_sum += evaluation.policy[actions[i]];
  }

  const float uniform_prior = 1.0f / static_cast<float>(count);
  TreeNode* children = pool.AllocateArray(static_cast<std::size_t>(count));

  for (int i = 0; i < count; ++i) {
    const float prior =
        (policy_sum > 0.0)
            ? static_cast<float>(evaluation.policy[actions[i]] / policy_sum)
            : uniform_prior;
    children[i].Reset(actions[i], prior);
  }

  return children;
}

// Traverses from `root` to a leaf, marking pending visits on depth >= 1 nodes
// (skipping `root` to avoid unnecessary atomic contention on the hottest node).
TreeNode* Selection(TreeNode* root, GamePosition& sim,
                    const SearchOptions& options,
                    std::vector<TreeNode*>& path) {
  TreeNode* node = root;
  int node_pending = 0;

  while (node->expand_state.load(std::memory_order_acquire) ==
         ExpandState::kExpanded) {
    if (node->child_count == 0) break;

    const int visits = node->LoadStats().visits;
    const float parent_count = ExplorationCount(visits, node_pending, options);

    TreeNode* child = BestChild(*node, parent_count, options);
    node_pending = child->AddPending();

    sim.PlayMove(child->action);
    node = child;
    path.push_back(node);
  }

  return node;
}

// Claims expansion via CAS before allocating from the thread-local pool so
// colliding threads skip both move generation and pool allocation.
void Expansion(TreeNode* leaf, const GamePosition& sim,
               const Evaluation& evaluation, NodePool<TreeNode>& pool,
               SearchTiming& local_timing, SearchTiming* timer_ptr) {
  ExpandState expected = ExpandState::kUnexpanded;
  if (!leaf->expand_state.compare_exchange_strong(
          expected, ExpandState::kExpanding, std::memory_order_acq_rel,
          std::memory_order_acquire)) {
    ++local_timing.collisions;
    return;
  }

  PhaseTimer timer(timer_ptr, &SearchTiming::expansion_ms);
  std::array<Action, kActionCount> actions{};
  const int count = sim.FillLegalActions(actions);
  leaf->children = BuildChildren(actions.data(), count, evaluation, pool);
  leaf->child_count = static_cast<std::int16_t>(count);
  leaf->expand_state.store(ExpandState::kExpanded, std::memory_order_release);
  local_timing.nodes_allocated += count;
}

// Propagates `leaf_value` back along `path` with one atomic RMW per node.
void Backpropagation(TreeNode& root, const std::vector<TreeNode*>& path,
                     float leaf_value) {
  float value = -leaf_value;

  for (auto it = path.rbegin(); it != path.rend(); ++it) {
    (**it).FinishPlayout(value);
    value = -value;
  }

  root.AddVisit();
}

// Executes one full MCTS playout on the lock-free pooled tree.
void RunPlayout(TreeNode& root, const GamePosition& position,
                const SearchOptions& options, InferenceQueue::Client& queue,
                std::vector<TreeNode*>& path, NodePool<TreeNode>& pool,
                SearchTiming& local_timing, SearchTiming* timer_ptr) {
  GamePosition sim = position;
  path.clear();

  TreeNode* leaf = nullptr;

  // 1. Selection
  {
    PhaseTimer timer(timer_ptr, &SearchTiming::selection_ms);
    leaf = Selection(&root, sim, options, path);
  }

  // 2. Evaluation & 3. Expansion
  float leaf_value = 0.0f;
  if (sim.is_terminal()) {
    if (sim.winner().has_value()) {
      leaf_value = (*sim.winner() == sim.current_player()) ? 1.0f : -1.0f;
    }
  } else {
    Evaluation evaluation;
    {
      PhaseTimer timer(timer_ptr, &SearchTiming::evaluation_ms);
      evaluation = queue.Evaluate(sim);
    }
    leaf_value = evaluation.value;

    Expansion(leaf, sim, evaluation, pool, local_timing, timer_ptr);
  }

  // 4. Backpropagation
  {
    PhaseTimer timer(timer_ptr, &SearchTiming::backup_ms);
    Backpropagation(root, path, leaf_value);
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

// Owns per-thread node pools reused across MCTS::Search() calls.
struct MCTS::PoolCache {
  std::vector<NodePool<TreeNode>> pools;
};

MCTS::MCTS(SearchOptions options)
    : options_(options), pool_cache_(std::make_unique<PoolCache>()) {
  if (!options_.IsValid()) {
    throw std::invalid_argument(
        "Search requires valid search and move sampling options");
  }
}

MCTS::~MCTS() = default;

std::vector<MoveStats> MCTS::Search(const GamePosition& position,
                                    PolicyValueEvaluator& evaluator,
                                    SearchTiming* timing) {
  if (timing) *timing = {};
  if (position.is_terminal()) return {};

  const int num_workers = options_.threads;

  // Reuse per-thread pools across searches, rewinding cursors before each move.
  auto& pools = pool_cache_->pools;
  if (pools.size() < static_cast<std::size_t>(num_workers)) {
    pools.resize(static_cast<std::size_t>(num_workers));
  }
  for (int i = 0; i < num_workers; ++i) {
    pools[static_cast<std::size_t>(i)].Reset();
  }

  // Pre-evaluate and expand the root before starting parallel playouts so
  // workers fan out immediately without an initial root collision.
  TreeNode root;
  std::int64_t root_nodes = 1;
  const Clock::time_point deadline =
      Clock::now() + std::chrono::milliseconds(options_.think_time_ms);

  {
    const auto eval_start = Clock::now();
    const Evaluation root_eval = evaluator.Evaluate(position);
    const double eval_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - eval_start)
            .count();

    if (timing) {
      timing->evaluation_ms += eval_ms;
      timing->inference_ms += eval_ms;
      ++timing->batches;
      ++timing->batched_positions;
    }

    {
      PhaseTimer timer(timing, &SearchTiming::expansion_ms);
      std::array<Action, kActionCount> actions{};
      const int count = position.FillLegalActions(actions);
      root.children =
          BuildChildren(actions.data(), count, root_eval, pools[0]);
      root.child_count = static_cast<std::int16_t>(count);
      root.expand_state.store(ExpandState::kExpanded,
                              std::memory_order_release);
      root_nodes += count;
    }

    root.AddVisit();

    if (timing) {
      ++timing->playouts;
      timing->nodes_allocated += root_nodes;
    }
  }

  const int remaining_playouts = options_.playouts - 1;
  const bool need_parallel =
      (options_.search_limit == SearchLimit::kThinkTime)
          ? (Clock::now() < deadline)
          : (remaining_playouts > 0);

  if (need_parallel) {
    InferenceQueue queue(evaluator, options_.batch_size,
                         std::chrono::microseconds(options_.batch_timeout_us));

    std::vector<InferenceQueue::Client> clients;
    clients.reserve(static_cast<std::size_t>(num_workers));
    for (int i = 0; i < num_workers; ++i) {
      clients.push_back(queue.Connect());
    }

    std::atomic<int> dispatched{0};
    std::atomic<bool> stop{false};

    const auto claim_playout = [&] {
      if (stop.load(std::memory_order_relaxed)) return false;

      if (options_.search_limit == SearchLimit::kThinkTime) {
        return Clock::now() < deadline;
      }

      return dispatched.fetch_add(1, std::memory_order_relaxed) <
             remaining_playouts;
    };

    // Thread 0 batches inference for workers on threads 1..num_workers.
    const int team = num_workers + 1;
    int team_size = 0;
    OmpLock error_lock;
    std::exception_ptr first_error;
    std::vector<SearchTiming> worker_timings(
        static_cast<std::size_t>(num_workers));

    TeamSync sync;
    sync.Fork();
#pragma omp parallel num_threads(team)
    {
      sync.Enter();

      const int thread = omp_get_thread_num();
      const bool complete = omp_get_num_threads() == team;
      if (thread == 0) team_size = omp_get_num_threads();

      if (complete && thread == 0) {
        queue.Run();
      } else if (complete) {
        const int worker_id = thread - 1;
        // Leaving this block disconnects the worker from the queue.
        InferenceQueue::Client client =
            std::move(clients[static_cast<std::size_t>(worker_id)]);
        NodePool<TreeNode>& pool = pools[static_cast<std::size_t>(worker_id)];

        // Accumulate timing on the thread stack to avoid false sharing.
        SearchTiming local_timing{};
        SearchTiming* timer_ptr = timing ? &local_timing : nullptr;

        std::vector<TreeNode*> path;
        path.reserve(kActionCount);

        try {
          while (claim_playout()) {
            RunPlayout(root, position, options_, client, path, pool,
                       local_timing, timer_ptr);
          }
        } catch (...) {
          {
            OmpLockGuard guard(error_lock);
            if (!first_error) first_error = std::current_exception();
          }
          stop.store(true, std::memory_order_relaxed);
        }

        worker_timings[static_cast<std::size_t>(worker_id)] = local_timing;
      }

      sync.Leave();
    }
    sync.Join();

    if (team_size != team) {
      throw std::runtime_error("OpenMP provided " + std::to_string(team_size) +
                               " of the " + std::to_string(team) +
                               " threads the search requires");
    }

    if (first_error) {
      std::rethrow_exception(first_error);
    }

    assert(CountPending(root) == 0);

    if (timing) {
      for (const SearchTiming& t : worker_timings) {
        *timing += t;
      }
      const InferenceQueue::Stats stats = queue.stats();
      timing->inference_ms += stats.inference_ms;
      timing->batches += stats.batches;
      timing->batched_positions += stats.batched_positions;
    }
  }

  // Collect visit counts, priors, and values for all root candidate moves.
  std::vector<MoveStats> stats;
  stats.reserve(static_cast<std::size_t>(root.child_count));

  for (int i = 0; i < root.child_count; ++i) {
    const TreeNode& child = root.children[i];
    stats.push_back(
        {child.action, child.LoadStats().visits, child.prior,
         child.MeanValue()});
  }

  return stats;
}
