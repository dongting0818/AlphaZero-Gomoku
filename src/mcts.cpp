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

#include "rng.h"
#include "rollout.h"

namespace {

using Clock = std::chrono::steady_clock;

constexpr Action kNoAction = -1;

// Scoped timer that accumulates elapsed milliseconds into a SearchTiming field.
// Avoids Clock::now() completely when `timing` is nullptr.
class PhaseTimer {
 public:
  PhaseTimer(SearchTiming* timing, double SearchTiming::*field)
      : elapsed_ms_(timing ? &(timing->*field) : nullptr) {
    if (elapsed_ms_) {
      start_ = Clock::now();
    }
  }

  ~PhaseTimer() {
    if (elapsed_ms_) {
      const auto elapsed =
          std::chrono::duration<double, std::milli>(Clock::now() - start_);
      *elapsed_ms_ += elapsed.count();
    }
  }

 private:
  double* elapsed_ms_;
  Clock::time_point start_;
};

// Uses the provided seed, or falls back to hardware entropy.
std::uint64_t ResolveSeed(std::optional<std::uint64_t> seed) {
  if (seed) return *seed;

  std::random_device rd;
  return (static_cast<std::uint64_t>(rd()) << 32) ^
         static_cast<std::uint64_t>(rd());
}

}  // namespace

// Single-threaded MCTS tree node storing visit and score statistics.
struct MCTS::TreeNode {
  TreeNode* parent = nullptr;
  Action action = kNoAction;
  int visits = 0;
  std::int64_t twice_wins = 0;  // win = +2, draw = +1, loss = +0
  std::vector<TreeNode> children;

  TreeNode(TreeNode* parent, Action action) : parent(parent), action(action) {}

  float WinRate() const {
    if (visits == 0) return 0.0f;

    return static_cast<float>(twice_wins) /
           static_cast<float>(kWinScore * visits);
  }
};

MCTS::MCTS(SearchOptions options, std::optional<std::uint64_t> seed)
    : options_(options), seed_(ResolveSeed(seed)) {
  if (!options_.IsValid()) {
    throw std::invalid_argument("MCTS requires valid SearchOptions");
  }
}

MCTS::~MCTS() = default;

MCTS::TreeNode* MCTS::BestChild(TreeNode* node) const {
  assert(!node->children.empty());

  TreeNode* best_child = nullptr;
  float best_uct = -std::numeric_limits<float>::infinity();
  const float log_parent_visits =
      node->visits > 0 ? std::log(static_cast<float>(node->visits)) : 0.0f;

  for (TreeNode& child : node->children) {
    if (child.visits == 0) return &child;

    const float exploration =
        options_.c_uct *
        std::sqrt(log_parent_visits / static_cast<float>(child.visits));
    const float uct = child.WinRate() + exploration;

    if (uct > best_uct) {
      best_uct = uct;
      best_child = &child;
    }
  }

  return best_child;
}

int MCTS::ExpandChildren(TreeNode* node, const GamePosition& position) {
  std::array<Action, kActionCount> actions{};
  const int count = position.FillLegalActions(actions);

  node->children.reserve(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) {
    node->children.emplace_back(node, actions[i]);
  }

  return count;
}

MCTS::TreeNode* MCTS::Selection(TreeNode* root, GamePosition& sim) const {
  TreeNode* node = root;

  while (!node->children.empty()) {
    node = BestChild(node);
    sim.PlayMove(node->action);
  }

  return node;
}

MCTS::TreeNode* MCTS::Expansion(TreeNode* leaf, GamePosition& sim,
                                std::int64_t& node_count) const {
  if (sim.is_terminal() || leaf->visits == 0) {
    return leaf;
  }

  const int added = ExpandChildren(leaf, sim);
  node_count += added;

  if (added == 0) {
    return leaf;
  }

  TreeNode* child = &leaf->children.front();
  sim.PlayMove(child->action);

  return child;
}

int MCTS::Simulation(const GamePosition& position, Rng& rng) const {
  return Rollout(position, rng);
}

void MCTS::Backpropagation(TreeNode* node, int score) const {
  for (TreeNode* current = node; current != nullptr;
       current = current->parent) {
    ++current->visits;
    current->twice_wins += score;
    score = kWinScore - score;
  }
}

std::vector<MoveStats> MCTS::Search(const GamePosition& position,
                                    SearchTiming* timing) {
  if (timing) *timing = {};
  if (position.is_terminal()) return {};

  Rng rng(seed_);
  seed_ = rng.NextU64();

  // Expand the root before starting playouts.
  TreeNode root(nullptr, kNoAction);
  std::int64_t node_count = 1;

  {
    PhaseTimer timer(timing, &SearchTiming::expansion_ms);
    node_count += ExpandChildren(&root, position);
  }

  // Configure search budget (by playout count or think time).
  const Clock::time_point deadline =
      Clock::now() + std::chrono::milliseconds(options_.think_time_ms);

  std::int64_t playouts = 0;
  auto has_budget = [&] {
    if (options_.search_limit == SearchLimit::kThinkTime) {
      return Clock::now() < deadline;
    }
    return playouts < options_.playouts;
  };

  while (has_budget()) {
    GamePosition sim = position;
    TreeNode* node = nullptr;

    // 1. Selection
    {
      PhaseTimer timer(timing, &SearchTiming::selection_ms);
      node = Selection(&root, sim);
    }

    // 2. Expansion
    if (!sim.is_terminal() && node->visits > 0) {
      PhaseTimer timer(timing, &SearchTiming::expansion_ms);
      node = Expansion(node, sim, node_count);
    }

    // 3. Simulation
    int rollout_score = 0;
    {
      PhaseTimer timer(timing, &SearchTiming::rollout_ms);
      rollout_score = Simulation(sim, rng);
    }

    // 4. Backpropagation (flip perspective to the player who moved into `node`)
    {
      PhaseTimer timer(timing, &SearchTiming::backup_ms);
      Backpropagation(node, kWinScore - rollout_score);
    }

    ++playouts;
  }

  if (timing) {
    timing->playouts = playouts;
    timing->nodes_allocated = node_count;
  }

  // Collect visit counts and win rates for all root candidate moves.
  std::vector<MoveStats> stats;
  stats.reserve(root.children.size());

  for (const TreeNode& child : root.children) {
    stats.push_back({child.action, child.visits, child.WinRate()});
  }

  return stats;
}
