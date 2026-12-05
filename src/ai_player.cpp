#include "ai_player.h"

#include <random>
#include <vector>

namespace {

std::uint64_t DefaultSeed() {
  std::random_device rd;
  return (static_cast<std::uint64_t>(rd()) << 32) ^
         static_cast<std::uint64_t>(rd());
}

}  // namespace

AIPlayer::AIPlayer(SearchOptions options, std::optional<std::uint64_t> seed)
    : mcts_(options, seed),
      rng_(seed ? (*seed ^ 0xa0761d6478bd642fULL) : DefaultSeed()) {}

std::optional<Action> AIPlayer::PickMove(const GamePosition& position,
                                         SearchTiming* timing) {
  const std::vector<MoveStats> candidates = mcts_.Search(position, timing);
  if (candidates.empty()) return std::nullopt;

  // Pick the most visited move; break exact ties randomly.
  int best_visits = -1;
  std::vector<Action> best_actions;
  for (const MoveStats& move : candidates) {
    if (move.visits > best_visits) {
      best_visits = move.visits;
      best_actions.clear();
      best_actions.push_back(move.action);
    } else if (move.visits == best_visits) {
      best_actions.push_back(move.action);
    }
  }

  return best_actions[rng_.NextIndex(static_cast<int>(best_actions.size()))];
}
