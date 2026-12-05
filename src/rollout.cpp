#include "rollout.h"

#include <array>
#include <cassert>

FastRng::FastRng(std::uint64_t seed)
    : state_(seed != 0 ? seed : 0x9e3779b97f4a7c15ULL) {}

std::uint64_t FastRng::NextU64() {
  std::uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

int FastRng::NextIndex(int bound) {
  assert(bound > 0);
  // Lemire's fast range reduction: maps 32-bit uniform output into [0, bound).
  const std::uint64_t random32 = NextU64() >> 32;
  return static_cast<int>((random32 * static_cast<std::uint64_t>(bound)) >> 32);
}

int TerminalTwiceWins(const GamePosition& position, Player player) {
  assert(position.is_terminal());
  const auto winner = position.winner();
  if (!winner) return 1;
  return (*winner == player) ? 2 : 0;
}

int RunRandomRollout(GamePosition position, FastRng& rng) {
  const Player root_player = position.current_player();
  if (position.is_terminal()) return TerminalTwiceWins(position, root_player);

  std::array<Action, kActionCount> empty_cells{};
  int remaining = position.FillLegalActions(empty_cells);

  while (!position.is_terminal() && remaining > 0) {
    const int pick = rng.NextIndex(remaining);
    const Action action = empty_cells[pick];
    empty_cells[pick] = empty_cells[--remaining];
    position.PlayMove(action);
  }

  return TerminalTwiceWins(position, root_player);
}
