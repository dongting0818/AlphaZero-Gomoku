#pragma once

#include <filesystem>
#include <ostream>

#include "configuration.h"

// Options for a headless AI vs AI simulation run.
struct SimulationOptions {
  int num_games = 1;
  std::filesystem::path log_root = "logs";
};

// Runs `options.num_games` AI vs AI games, alternating colors and writing logs
// to a new subdirectory under `options.log_root`.
std::filesystem::path RunSimulation(const SimulationOptions& options,
                                    const Configuration& config,
                                    std::ostream* progress = nullptr);
