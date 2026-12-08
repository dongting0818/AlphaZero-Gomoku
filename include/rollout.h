#pragma once

#include "game_position.h"
#include "rng.h"

// Twice-wins score encoding to keep draw (+0.5) as an integer.
inline constexpr int kWinScore = 2;
inline constexpr int kDrawScore = 1;
inline constexpr int kLossScore = 0;

// Returns the terminal outcome from `player`'s perspective (win=2, draw=1,
// loss=0).
int TerminalScore(const GamePosition& position, Player player);

// Runs a uniform random rollout from `position` to a terminal state.
// Returns the outcome from `position.current_player()`'s perspective.
int Rollout(GamePosition position, Rng& rng);
