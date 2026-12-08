#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "game_position.h"
#include "search_options.h"

class Rng;

// Pure Monte Carlo Tree Search engine (single-threaded, lock-free baseline).
class MCTS {
 public:
  explicit MCTS(SearchOptions options = {},
                std::optional<std::uint64_t> seed = std::nullopt);
  MCTS(const MCTS&) = delete;
  MCTS& operator=(const MCTS&) = delete;
  ~MCTS();

  // Builds a fresh search tree from `position` and returns root move stats.
  std::vector<MoveStats> Search(const GamePosition& position,
                                SearchTiming* timing = nullptr);

  const SearchOptions& options() const { return options_; }

 private:
  struct TreeNode;

  // Traverses from `root` to a leaf node using UCT, advancing `sim`.
  TreeNode* Selection(TreeNode* root, GamePosition& sim) const;

  // Expands a visited non-terminal leaf and steps into its first child.
  TreeNode* Expansion(TreeNode* leaf, GamePosition& sim,
                      std::int64_t& node_count) const;

  // Runs a random rollout from `position` and returns the mover's score.
  int Simulation(const GamePosition& position, Rng& rng) const;

  // Propagates `score` up to the root, flipping perspective at each ply.
  void Backpropagation(TreeNode* node, int score) const;

  // Picks the child with the highest UCT value (unvisited children first).
  TreeNode* BestChild(TreeNode* node) const;

  // Populates `node->children` with all legal moves from `position`.
  static int ExpandChildren(TreeNode* node, const GamePosition& position);

  SearchOptions options_;
  std::uint64_t seed_;
};
