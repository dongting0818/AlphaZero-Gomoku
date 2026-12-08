#include "rollout.h"

#include <array>
#include <cassert>

int TerminalScore(const GamePosition& position, Player player) {
  assert(position.is_terminal());

  const auto winner = position.winner();
  if (!winner) return kDrawScore;

  return (*winner == player) ? kWinScore : kLossScore;
}

int Rollout(GamePosition position, Rng& rng) {
  const Player root_player = position.current_player();
  if (position.is_terminal()) {
    return TerminalScore(position, root_player);
  }

  std::array<Action, kActionCount> empty_cells{};
  int remaining = position.FillLegalActions(empty_cells);

  // Repeatedly play a random remaining legal move until the game ends.
  while (!position.is_terminal() && remaining > 0) {
    const int pick = rng.NextIndex(remaining);
    const Action action = empty_cells[pick];
    empty_cells[pick] = empty_cells[--remaining];

    position.PlayMove(action);
  }

  return TerminalScore(position, root_player);
}
