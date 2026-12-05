#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "configuration.h"
#include "simulation.h"
#include "test_support.h"

namespace {

using test::CheckThrows;

constexpr const char* kTempPrefix = "gomoku-simulation-test";

using Table = std::vector<std::vector<std::string>>;

std::string ReadFile(const std::filesystem::path& path) {
  std::ifstream in(path);
  CHECK(in.is_open());
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

Table ReadTable(const std::string& text, const std::string& section = "") {
  size_t start = 0;
  if (!section.empty()) {
    const std::string marker = '[' + section + "]\n";
    start = text.find(marker);
    CHECK(start != std::string::npos);
    start += marker.size();
  }

  std::istringstream input(text.substr(start));
  std::string line;
  std::getline(input, line);

  Table rows;
  while (std::getline(input, line) && !line.empty() && line.front() != '[') {
    std::istringstream row(line);
    std::vector<std::string> cells;
    std::string cell;
    while (std::getline(row, cell, ',')) cells.push_back(cell);
    rows.push_back(cells);
  }
  return rows;
}

Configuration FastConfig() {
  Configuration config;
  SearchOptions p1;
  p1.playouts = 25;
  SearchOptions p2;
  p2.playouts = 30;
  config.set_ai_options(AIPlayerId::kPlayer1, p1);
  config.set_ai_options(AIPlayerId::kPlayer2, p2);
  return config;
}

void SimulationLogsAndAlternatingColors() {
  test::TempDirectory temp(kTempPrefix);
  SimulationOptions options;
  options.num_games = 2;
  options.log_root = temp.path;

  std::ostringstream progress;
  const auto directory = RunSimulation(options, FastConfig(), &progress);
  CHECK(directory.parent_path() == temp.path);

  const auto games = ReadTable(ReadFile(directory / "games.csv"));
  CHECK(games.size() == 2);
  CHECK(games[0][1] == "1" && games[0][2] == "2");
  CHECK(games[1][1] == "2" && games[1][2] == "1");

  const auto moves = ReadTable(ReadFile(directory / "moves.csv"));
  CHECK(!moves.empty());
  for (const auto& row : moves) {
    // game,move,player_id,color,row,col,think,sel,exp,rollout,backup,
    // playouts,collisions,nodes_allocated
    CHECK(row.size() == 14);
    for (size_t i = 6; i < 11; ++i) {
      const double value = std::stod(row[i]);
      CHECK(std::isfinite(value) && value >= 0.0);
    }
    CHECK(std::stoll(row[11]) > 0);
    CHECK(std::stoll(row[13]) > 0);
  }

  const auto summary = ReadFile(directory / "summary.txt");
  CHECK(summary.find("status = complete\n") != std::string::npos);
  CHECK(summary.find("completed_games = 2\n") != std::string::npos);
  CHECK(summary.find("ai_player_1_playouts = 25\n") != std::string::npos);
  CHECK(summary.find("ai_player_2_playouts = 30\n") != std::string::npos);
  CHECK(summary.find("[counters]\n") != std::string::npos);

  const auto players = ReadTable(summary, "players");
  CHECK(players.size() == 6);
  const auto timing = ReadTable(summary, "timing");
  CHECK(timing.size() == 30);
  const auto counters = ReadTable(summary, "counters");
  CHECK(counters.size() == 18);

  CHECK(progress.str().find("Game 2/2:") != std::string::npos);
}

void SimulationValidation() {
  test::TempDirectory temp(kTempPrefix);
  SimulationOptions options;
  options.log_root = temp.path;

  for (int count : {0, -1}) {
    options.num_games = count;
    CheckThrows<std::invalid_argument>(
        [&] { RunSimulation(options, FastConfig()); });
  }

  options.num_games = 1;
  options.log_root = temp.path / "regular-file";
  std::ofstream(options.log_root) << "not a directory";
  CheckThrows<std::filesystem::filesystem_error>(
      [&] { RunSimulation(options, FastConfig()); });
}

}  // namespace

int main() {
  const std::pair<const char*, void (*)()> tests[] = {
      {"simulation logs and alternating colors",
       SimulationLogsAndAlternatingColors},
      {"simulation validation", SimulationValidation},
  };

  int failures = 0;
  for (const auto& [name, test] : tests) {
    try {
      test();
      std::cout << "PASS " << name << '\n';
    } catch (const std::exception& error) {
      ++failures;
      std::cerr << "FAIL " << name << ": " << error.what() << '\n';
    }
  }
  return failures == 0 ? 0 : 1;
}
