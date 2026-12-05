#include "mcts.h"

#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "rollout.h"

namespace {

using Clock = std::chrono::steady_clock;

constexpr Action kNoAction = -1;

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

// Pure single-threaded tree node (no atomics, no locks).
struct TreeNode {
  TreeNode* parent = nullptr;
  Action action = kNoAction;
  int visits = 0;
  std::int64_t twice_wins = 0;  // win = +2, draw = +1, loss = +0
  std::vector<TreeNode> children;

  TreeNode(TreeNode* parent, Action action) : parent(parent), action(action) {}

  float WinRate() const {
    return visits > 0
               ? static_cast<float>(twice_wins) / (2.0f * static_cast<float>(visits))
               : 0.0f;
  }

  // Standard UCT formula: W/N + c * sqrt(ln(N_parent) / N).
  TreeNode* SelectChild(float c_uct) {
    assert(!children.empty());
    TreeNode* best_child = nullptr;
    float best_score = -std::numeric_limits<float>::infinity();
    const float log_parent =
        visits > 0 ? std::log(static_cast<float>(visits)) : 0.0f;

    for (TreeNode& child : children) {
      if (child.visits == 0) return &child;
      const float exploration =
          c_uct * std::sqrt(log_parent / static_cast<float>(child.visits));
      const float score = child.WinRate() + exploration;
      if (score > best_score) {
        best_score = score;
        best_child = &child;
      }
    }
    return best_child;
  }

  // Expands all legal moves from `position`. Returns the number of new nodes.
  int Expand(const GamePosition& position) {
    std::array<Action, kActionCount> actions{};
    const int count = position.FillLegalActions(actions);
    children.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
      children.emplace_back(this, actions[i]);
    }
    return count;
  }

  // Propagates `twice_wins_for_mover` up to the root, flipping each ply.
  void Backup(int outcome) {
    for (TreeNode* node = this; node != nullptr; node = node->parent) {
      ++node->visits;
      node->twice_wins += outcome;
      outcome = 2 - outcome;
    }
  }
};

std::uint64_t ResolveSeed(std::optional<std::uint64_t> seed) {
  if (seed) return *seed;
  std::random_device rd;
  return (static_cast<std::uint64_t>(rd()) << 32) ^
         static_cast<std::uint64_t>(rd());
}

}  // namespace

MCTS::MCTS(SearchOptions options, std::optional<std::uint64_t> seed)
    : options_(options), seed_(ResolveSeed(seed)) {
  if (!options_.IsValid()) {
    throw std::invalid_argument("MCTS requires valid SearchOptions");
  }
}

MCTS::~MCTS() = default;

std::vector<MoveStats> MCTS::Search(const GamePosition& position,
                                    SearchTiming* timing) {
  if (timing) *timing = {};
  if (position.is_terminal()) return {};

  FastRng rng(seed_);
  seed_ = rng.NextU64();

  TreeNode root(nullptr, kNoAction);
  std::int64_t nodes_allocated = 1;
  {
    PhaseTimer timer(timing, &SearchTiming::expansion_ms);
    nodes_allocated += root.Expand(position);
  }

  const Clock::time_point deadline =
      Clock::now() + std::chrono::milliseconds(options_.think_time_ms);

  std::int64_t completed_playouts = 0;
  auto has_budget = [&] {
    if (options_.search_limit == SearchLimit::kThinkTime) {
      return Clock::now() < deadline;
    }
    return completed_playouts < options_.playouts;
  };

  while (has_budget()) {
    GamePosition sim = position;
    TreeNode* node = &root;

    // 1. Selection.
    {
      PhaseTimer timer(timing, &SearchTiming::selection_ms);
      while (!node->children.empty()) {
        node = node->SelectChild(options_.c_uct);
        sim.PlayMove(node->action);
      }
    }

    // 2. Lazy expansion: expand a non-terminal leaf once it has been visited.
    if (!sim.is_terminal() && node->visits > 0) {
      PhaseTimer timer(timing, &SearchTiming::expansion_ms);
      const int added = node->Expand(sim);
      nodes_allocated += added;
      if (added > 0) {
        node = &node->children.front();
        sim.PlayMove(node->action);
      }
    }

    // 3. Rollout.
    int outcome_for_to_move = 0;
    {
      PhaseTimer timer(timing, &SearchTiming::rollout_ms);
      outcome_for_to_move = RunRandomRollout(sim, rng);
    }

    // 4. Backup (flip perspective to the player who moved into `node`).
    {
      PhaseTimer timer(timing, &SearchTiming::backup_ms);
      node->Backup(2 - outcome_for_to_move);
    }

    ++completed_playouts;
  }

  if (timing) {
    timing->playouts = completed_playouts;
    timing->nodes_allocated = nodes_allocated;
  }

  std::vector<MoveStats> stats;
  stats.reserve(root.children.size());
  for (const TreeNode& child : root.children) {
    stats.push_back({child.action, child.visits, child.WinRate()});
  }
  return stats;
}
