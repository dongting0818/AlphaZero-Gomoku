#pragma once

#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "game_position.h"
#include "node_pool.h"
#include "rng.h"
#include "rollout.h"
#include "search_options.h"

namespace mcts_internal {

using Clock = std::chrono::steady_clock;

inline constexpr Action kNoAction = -1;
inline constexpr std::size_t kCacheLineSize = 64;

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

// Derives an independent per-worker seed from the search seed.
inline std::uint64_t DeriveWorkerSeed(std::uint64_t seed, int worker_id) {
  return seed ^
         (static_cast<std::uint64_t>(worker_id + 1) * 0x9e3779b97f4a7c15ULL);
}

}  // namespace mcts_internal

// Single-threaded pooled MCTS tree and phases shared by Root and Leaf.
namespace mcts_seq {

struct TreeNode {
  TreeNode* parent = nullptr;
  Action action = mcts_internal::kNoAction;
  int visits = 0;
  std::int64_t twice_wins = 0;  // win = +2, draw = +1, loss = +0
  TreeNode* children = nullptr;
  int child_count = 0;

  // Initializes fields when reusing a pooled node across searches.
  void Reset(TreeNode* parent_node, Action move) {
    parent = parent_node;
    action = move;
    visits = 0;
    twice_wins = 0;
    children = nullptr;
    child_count = 0;
  }

  float WinRate() const {
    if (visits == 0) return 0.0f;

    return static_cast<float>(twice_wins) /
           static_cast<float>(kWinScore * visits);
  }
};

// Picks the child with the highest UCT value (unvisited children first).
inline TreeNode* BestChild(TreeNode* node, float c_uct) {
  assert(node->child_count > 0);

  TreeNode* best_child = &node->children[0];
  float best_uct = -std::numeric_limits<float>::infinity();
  const float log_parent_visits =
      node->visits > 1 ? std::log(static_cast<float>(node->visits)) : 0.0f;

  for (int i = 0; i < node->child_count; ++i) {
    TreeNode& child = node->children[i];
    if (child.visits == 0) return &child;

    const float exploration =
        c_uct *
        std::sqrt(log_parent_visits / static_cast<float>(child.visits));
    const float uct = child.WinRate() + exploration;

    if (uct > best_uct) {
      best_uct = uct;
      best_child = &child;
    }
  }

  return best_child;
}

// Allocates child nodes from `pool` for all legal moves from `position`.
inline int ExpandChildren(TreeNode* node, const GamePosition& position,
                          NodePool<TreeNode>& pool) {
  std::array<Action, kActionCount> actions{};
  const int count = position.FillLegalActions(actions);
  if (count == 0) return 0;

  TreeNode* children = pool.AllocateArray(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    children[i].Reset(node, actions[i]);
  }

  node->children = children;
  node->child_count = count;
  return count;
}

// Traverses from `root` to a leaf node using UCT, advancing `sim`.
inline TreeNode* Selection(TreeNode* root, GamePosition& sim, float c_uct) {
  TreeNode* node = root;

  while (node->child_count > 0) {
    node = BestChild(node, c_uct);
    sim.PlayMove(node->action);
  }

  return node;
}

// Expands a visited non-terminal leaf and steps into its first child.
inline TreeNode* Expansion(TreeNode* leaf, GamePosition& sim,
                           NodePool<TreeNode>& pool, std::int64_t& node_count) {
  if (sim.is_terminal() || leaf->visits == 0) {
    return leaf;
  }

  const int added = ExpandChildren(leaf, sim, pool);
  node_count += added;

  if (added == 0) {
    return leaf;
  }

  TreeNode* child = &leaf->children[0];
  sim.PlayMove(child->action);

  return child;
}

// Runs a random rollout from `position` and returns the mover's score.
inline int Simulation(const GamePosition& position, Rng& rng) {
  return Rollout(position, rng);
}

// Propagates `score` from `count` rollouts up to the root, flipping each ply.
inline void Backpropagation(TreeNode* node, int score, int count = 1) {
  for (TreeNode* current = node; current != nullptr;
       current = current->parent) {
    current->visits += count;
    current->twice_wins += score;
    score = kWinScore * count - score;
  }
}

}  // namespace mcts_seq

namespace mcts_internal {

struct TreePoolCache;
void DestroyTreePoolCache(TreePoolCache* cache);

// Reusable per-MCTS pool storage persisted across Search() calls.
struct PoolCache {
  std::vector<NodePool<mcts_seq::TreeNode>> seq_pools;
  std::unique_ptr<TreePoolCache, decltype(&DestroyTreePoolCache)> tree_pools{
      nullptr, &DestroyTreePoolCache};
};

// Parallel MCTS strategy entry points (implemented in mcts_tree/root/leaf.cpp).
std::vector<MoveStats> SearchTree(const GamePosition& position,
                                  const SearchOptions& options,
                                  std::uint64_t seed, PoolCache& pool_cache,
                                  SearchTiming* timing);

std::vector<MoveStats> SearchRoot(const GamePosition& position,
                                  const SearchOptions& options,
                                  std::uint64_t seed, PoolCache& pool_cache,
                                  SearchTiming* timing);

std::vector<MoveStats> SearchLeaf(const GamePosition& position,
                                  const SearchOptions& options,
                                  std::uint64_t seed, PoolCache& pool_cache,
                                  SearchTiming* timing);

}  // namespace mcts_internal
