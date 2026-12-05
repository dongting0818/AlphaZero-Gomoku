#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ai_player.h"
#include "configuration.h"
#include "file_manager.h"
#include "game.h"
#include "match.h"
#include "mcts.h"
#include "replay_controller.h"
#include "rollout.h"
#include "test_support.h"

namespace {

using test::CheckThrows;
using test::DrawMoves;

bool Near(float a, float b) { return std::abs(a - b) < 1e-4f; }

GamePosition PositionBeforeWin(Player player) {
  GamePosition position;
  if (player == Player::kWhite) position.PlayMove(ToAction(14, 14));
  for (int col = 0; col < 4; ++col) {
    position.PlayMove(ToAction(7, col));
    position.PlayMove(ToAction(0, col));
  }
  CHECK(position.current_player() == player);
  return position;
}

struct ScopedTempDir {
  std::filesystem::path original;
  std::filesystem::path directory;

  explicit ScopedTempDir(const std::string& prefix)
      : original(std::filesystem::current_path()),
        directory(original /
                  (prefix + "-" +
                   std::to_string(std::chrono::steady_clock::now()
                                      .time_since_epoch()
                                      .count()))) {
    std::filesystem::create_directories(directory);
    std::filesystem::current_path(directory);
  }

  ~ScopedTempDir() {
    std::filesystem::current_path(original);
    std::error_code ec;
    std::filesystem::remove_all(directory, ec);
  }
};

// ---------------------------------------------------------------------------
// Board and position rules
// ---------------------------------------------------------------------------

void BoardRules() {
  Board board;
  CHECK(board.stone_count() == 0);
  CHECK(board.LegalActions().size() == kActionCount);

  std::array<Action, kActionCount> filled{};
  CHECK(board.FillLegalActions(filled) == kActionCount);
  CHECK(filled[0] == 0 && filled[kActionCount - 1] == kActionCount - 1);

  for (const auto& cell : std::vector<std::pair<int, int>>{
           {-1, 0}, {0, -1}, {kBoardSize, 0}, {0, kBoardSize}}) {
    CHECK(!IsValidCell(cell.first, cell.second));
  }

  CHECK(!board.IsLegalMove(-1));
  CHECK(!board.IsLegalMove(kActionCount));
  board.PlaceStone(ToAction(0, 1), Player::kBlack);
  CHECK(!board.IsLegalMove(ToAction(0, 1)));
  CHECK(board.stone_count() == 1);
  CHECK(board.GetCell(ToAction(0, 1)) == Cell::kBlack);
  CHECK(board.FillLegalActions(filled) == kActionCount - 1);

  const int directions[][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};
  for (const auto& direction : directions) {
    board.Reset();
    const int start_col = direction[1] < 0 ? kBoardSize - 1 : 0;
    for (int i = 0; i < 6; ++i) {
      const int row = i * direction[0];
      const int col = start_col + i * direction[1];
      const Action action = ToAction(row, col);
      board.PlaceStone(action, Player::kWhite);
      CHECK(board.CheckWin(action, Player::kWhite) == (i >= 4));
      CHECK(!board.CheckWin(action, Player::kBlack));
    }
  }

  board.Reset();
  for (Action action = 0; action < kActionCount; ++action) {
    board.PlaceStone(action, Player::kBlack);
  }
  CHECK(board.IsFull());
  CHECK(board.LegalActions().empty());
  CHECK(board.FillLegalActions(filled) == 0);
}

void PositionRules() {
  GamePosition position;
  CHECK(position.current_player() == Player::kBlack);
  CHECK(!position.last_move());
  CHECK(!position.is_terminal());

  position.PlayMove(ToAction(0, 1));
  CHECK(position.current_player() == Player::kWhite);
  CHECK(position.last_move() == ToAction(0, 1));
  CHECK(!position.IsLegalMove(ToAction(0, 1)));

  for (Player player : {Player::kBlack, Player::kWhite}) {
    auto win = PositionBeforeWin(player);
    win.PlayMove(ToAction(7, 4));
    CHECK(win.is_terminal());
    CHECK(win.winner() == player);
    CHECK(win.current_player() == Opponent(player));
    CHECK(win.LegalActions().empty());
  }

  GamePosition draw;
  for (Action action : DrawMoves()) {
    CHECK(!draw.is_terminal());
    draw.PlayMove(action);
  }
  CHECK(draw.result() == PositionResult::kDraw);
  CHECK(!draw.winner());
}

// ---------------------------------------------------------------------------
// Game flow, modes, and timers
// ---------------------------------------------------------------------------

void GameUndoAndReplay() {
  Configuration config;
  config.set_undo_enabled(true);
  config.set_time_limit_enabled(false);

  Game game(config);
  game.Start();
  CHECK(!game.TryPlaceStone(-1));
  CHECK(!game.TryPlaceStone(kActionCount));
  CHECK(game.TryPlaceStone(ToAction(0, 1)));
  CHECK(!game.TryPlaceStone(ToAction(0, 1)));
  CHECK(game.TryPlaceStone(ToAction(14, 12)));
  CHECK(game.TryPlaceStone(ToAction(4, 6)));
  CHECK(game.TryPlaceStone(ToAction(9, 8)));

  game.Undo();
  CHECK(game.current_player() == Player::kBlack);
  CHECK(game.next_move_number() == 3);
  CHECK(game.record().size() == 2);
  CHECK(game.position().last_move() == ToAction(14, 12));
  CHECK(game.board().GetCell(ToAction(4, 6)) == Cell::kEmpty);
  CHECK(game.board().GetCell(ToAction(9, 8)) == Cell::kEmpty);

  game.Undo();
  CHECK(!game.position().last_move());
  CHECK(game.next_move_number() == 1);

  for (int col = 0; col < 4; ++col) {
    CHECK(game.TryPlaceStone(ToAction(7, col)));
    CHECK(game.TryPlaceStone(ToAction(0, col)));
  }
  CHECK(game.TryPlaceStone(ToAction(7, 4)));
  CHECK(game.state() == Game::State::kWin);
  CHECK(game.winner() == Player::kBlack);
  CHECK(!game.TryPlaceStone(ToAction(10, 10)));
}

void GameModesAndTimers() {
  Configuration config;
  config.set_time_limit_enabled(true);
  config.set_time_limit_seconds(60);
  config.set_undo_enabled(true);

  Game human(config);
  CHECK(human.mode() == Game::Mode::kPlayerVsPlayer);
  CHECK(DefaultSeats(Game::Mode::kPlayerVsPlayer) == Seats{});
  CHECK(human.GetSecondsRemaining() > 0.0f);

  Game mixed(config, Game::Mode::kPlayerVsAI);
  CHECK(!mixed.IsAIPlayer(Player::kBlack));
  CHECK(mixed.IsAIPlayer(Player::kWhite));
  CHECK((DefaultSeats(Game::Mode::kPlayerVsAI) ==
         Seats{std::nullopt, AIPlayerId::kPlayer1}));
  CHECK(mixed.TryPlaceStone(ToAction(7, 7)));
  CHECK(mixed.GetSecondsRemaining() == -1.0f);

  Game self_play(config, Game::Mode::kAIvsAI);
  CHECK((DefaultSeats(Game::Mode::kAIvsAI) ==
         Seats{AIPlayerId::kPlayer1, AIPlayerId::kPlayer2}));
  CHECK(self_play.GetSecondsRemaining() == -1.0f);
}

// ---------------------------------------------------------------------------
// Configuration and file persistence
// ---------------------------------------------------------------------------

void AIConfiguration() {
  ScopedTempDir temp_dir("test-ai-config");

  Configuration defaults;
  for (AIPlayerId player : {AIPlayerId::kPlayer1, AIPlayerId::kPlayer2}) {
    const SearchOptions& opts = defaults.ai_options(player);
    CHECK(opts.playouts == 3200);
    CHECK(Near(opts.c_uct, SearchOptions::kDefaultCUct));
    CHECK(opts.search_limit == SearchLimit::kPlayouts);
    CHECK(opts.think_time_ms == 1000);
    CHECK(opts.parallel_strategy == ParallelStrategy::kTree);
    CHECK(opts.tree_mode == TreeMode::kWuUct);
    CHECK(Near(opts.virtual_loss, 3.0f));
    CHECK(opts.threads == 1);
  }

  SearchOptions p1;
  p1.c_uct = 1.25f;
  p1.playouts = 500;
  p1.search_limit = SearchLimit::kThinkTime;
  p1.think_time_ms = 250;
  p1.parallel_strategy = ParallelStrategy::kRoot;
  p1.tree_mode = TreeMode::kVirtualLoss;
  p1.virtual_loss = 2.5f;
  p1.threads = 4;

  SearchOptions p2;
  p2.c_uct = 2.0f;
  p2.playouts = 800;
  p2.parallel_strategy = ParallelStrategy::kLeaf;
  p2.tree_mode = TreeMode::kNone;
  p2.threads = 8;

  defaults.set_undo_enabled(true);
  defaults.set_time_limit_seconds(30);
  defaults.set_ai_options(AIPlayerId::kPlayer1, p1);
  defaults.set_ai_options(AIPlayerId::kPlayer2, p2);
  defaults.Save();

  Configuration restored;
  CHECK(restored.undo_enabled());
  CHECK(restored.time_limit_seconds() == 30);

  const SearchOptions& r1 = restored.ai_options(AIPlayerId::kPlayer1);
  CHECK(Near(r1.c_uct, 1.25f));
  CHECK(r1.playouts == 500);
  CHECK(r1.search_limit == SearchLimit::kThinkTime);
  CHECK(r1.think_time_ms == 250);
  CHECK(r1.parallel_strategy == ParallelStrategy::kRoot);
  CHECK(r1.tree_mode == TreeMode::kVirtualLoss);
  CHECK(Near(r1.virtual_loss, 2.5f));
  CHECK(r1.threads == 4);

  const SearchOptions& r2 = restored.ai_options(AIPlayerId::kPlayer2);
  CHECK(Near(r2.c_uct, 2.0f));
  CHECK(r2.playouts == 800);
  CHECK(r2.parallel_strategy == ParallelStrategy::kLeaf);
  CHECK(r2.tree_mode == TreeMode::kNone);
  CHECK(r2.threads == 8);

  // Invalid options must fail validation and throw.
  SearchOptions bad;
  bad.c_uct = 0.0f;
  CHECK(!bad.IsValid());
  CheckThrows<std::invalid_argument>([&] { MCTS mcts(bad); });
  CheckThrows<std::invalid_argument>(
      [&] { restored.set_ai_options(AIPlayerId::kPlayer1, bad); });

  bad = SearchOptions{};
  bad.playouts = 0;
  CHECK(!bad.IsValid());

  bad = SearchOptions{};
  bad.think_time_ms = -5;
  CHECK(!bad.IsValid());

  bad = SearchOptions{};
  bad.virtual_loss = 0.0f;
  CHECK(!bad.IsValid());

  bad = SearchOptions{};
  bad.threads = 0;
  CHECK(!bad.IsValid());
  bad.threads = SearchOptions::kMaxThreads + 1;
  CHECK(!bad.IsValid());

  // Malformed config values fall back to defaults.
  {
    std::ofstream file("gomoku.cfg");
    file << "ai_player_1_playouts = -10\n"
         << "ai_player_1_c_uct = nan\n"
         << "ai_player_1_parallel_strategy = invalid\n"
         << "ai_player_1_tree_mode = wu_puct\n"
         << "ai_player_1_threads = 999\n";
  }
  Configuration sanitized;
  const SearchOptions& s1 = sanitized.ai_options(AIPlayerId::kPlayer1);
  CHECK(s1.IsValid());
  CHECK(s1.playouts == 3200);
  CHECK(Near(s1.c_uct, SearchOptions::kDefaultCUct));
  CHECK(s1.parallel_strategy == ParallelStrategy::kTree);
  CHECK(s1.tree_mode == TreeMode::kWuUct);
  CHECK(s1.threads == 1);
}

void SavedGameFiles() {
  ScopedTempDir temp_dir("test-saved-games");
  std::filesystem::create_directory("saves");

  GameRecord record;
  record.AddMove({1, Player::kBlack, 7, 7});
  GameMetadata metadata;
  metadata.total_moves = 1;
  record.Finalize(metadata);

  CHECK(FileManager::Save(record, "saves/b.gom"));
  CHECK(FileManager::Save(record, "saves/a game.gom"));

  const auto paths = FileManager::ListGameFiles("saves");
  CHECK(paths ==
        std::vector<std::string>({"saves/a game.gom", "saves/b.gom"}));

  ReplayController replay;
  CHECK(replay.Load("saves/b.gom"));
  CHECK(replay.total_moves() == 1);
  replay.Seek(1);
  CHECK(replay.position().board().GetCell(ToAction(7, 7)) == Cell::kBlack);
}

// ---------------------------------------------------------------------------
// Rollout and Pure MCTS
// ---------------------------------------------------------------------------

void RolloutBehavior() {
  Rng rng(42);
  for (int i = 0; i < 20; ++i) {
    const int score = Rollout(GamePosition(), rng);
    CHECK(score == kLossScore || score == kDrawScore || score == kWinScore);
  }

  for (Player player : {Player::kBlack, Player::kWhite}) {
    auto win = PositionBeforeWin(player);
    win.PlayMove(ToAction(7, 4));
    CHECK(TerminalScore(win, player) == kWinScore);
    CHECK(TerminalScore(win, Opponent(player)) == kLossScore);
    // Current player after winning move is Opponent(player), who lost.
    CHECK(Rollout(win, rng) == kLossScore);
  }
}

void MctsSearchAndTactics() {
  // Terminal position returns empty stats and zero timing.
  {
    auto terminal = PositionBeforeWin(Player::kBlack);
    terminal.PlayMove(ToAction(7, 4));
    SearchOptions opts;
    opts.playouts = 50;
    MCTS mcts(opts, 123);
    SearchTiming timing;
    timing.rollout_ms = 99.0;
    CHECK(mcts.Search(terminal, &timing).empty());
    CHECK(timing.playouts == 0);
    CHECK(timing.rollout_ms == 0.0);
  }

  // Exact playout budget and visit conservation.
  {
    SearchOptions opts;
    opts.playouts = 400;
    MCTS mcts(opts, 12345);
    SearchTiming timing;
    const auto stats = mcts.Search(GamePosition(), &timing);
    CHECK(stats.size() == kActionCount);
    CHECK(timing.playouts == 400);
    CHECK(timing.nodes_allocated >= kActionCount + 1);
    const int total_visits = std::accumulate(
        stats.begin(), stats.end(), 0,
        [](int sum, const MoveStats& m) { return sum + m.visits; });
    CHECK(total_visits == 400);
  }

  // Immediate winning move detection for both Black and White.
  for (Player player : {Player::kBlack, Player::kWhite}) {
    const GamePosition pos = PositionBeforeWin(player);
    SearchOptions opts;
    opts.playouts = 2000;
    MCTS mcts(opts, 777);
    const auto stats = mcts.Search(pos);
    const auto best = std::max_element(
        stats.begin(), stats.end(),
        [](const MoveStats& a, const MoveStats& b) {
          return a.visits < b.visits;
        });
    CHECK(best != stats.end());
    CHECK(best->action == ToAction(7, 4));
    CHECK(Near(best->win_rate, 1.0f));
  }

  // Draw-in-1 move gives win_rate == 0.5.
  {
    GamePosition draw;
    const auto actions = DrawMoves();
    for (size_t i = 0; i + 1 < actions.size(); ++i) draw.PlayMove(actions[i]);
    SearchOptions opts;
    opts.playouts = 10;
    MCTS mcts(opts, 99);
    const auto stats = mcts.Search(draw);
    CHECK(stats.size() == 1);
    CHECK(stats[0].action == actions.back());
    CHECK(stats[0].visits == 10);
    CHECK(Near(stats[0].win_rate, 0.5f));
  }

  // Think-time limit mode completes and performs playouts.
  {
    SearchOptions opts;
    opts.search_limit = SearchLimit::kThinkTime;
    opts.think_time_ms = 20;
    MCTS mcts(opts, 555);
    SearchTiming timing;
    const auto stats = mcts.Search(GamePosition(), &timing);
    CHECK(stats.size() == kActionCount);
    CHECK(timing.playouts > 0);
  }

  // Deterministic reproducibility with identical seeds.
  {
    SearchOptions opts;
    opts.playouts = 150;
    AIPlayer a(opts, 2026);
    AIPlayer b(opts, 2026);
    const auto move_a = a.PickMove(GamePosition());
    const auto move_b = b.PickMove(GamePosition());
    CHECK(move_a.has_value() && move_a == move_b);
  }
}

void ParallelMctsStrategies() {
  struct Case {
    ParallelStrategy strategy;
    TreeMode mode;
  };
  const Case cases[] = {
      {ParallelStrategy::kTree, TreeMode::kNone},
      {ParallelStrategy::kTree, TreeMode::kVirtualLoss},
      {ParallelStrategy::kTree, TreeMode::kWuUct},
      {ParallelStrategy::kRoot, TreeMode::kNone},
      {ParallelStrategy::kLeaf, TreeMode::kNone},
  };

  for (const Case& c : cases) {
    SearchOptions opts;
    opts.parallel_strategy = c.strategy;
    opts.tree_mode = c.mode;
    opts.threads = 4;
    opts.playouts = 400;

    MCTS mcts(opts, 4242);
    SearchTiming timing;
    const auto stats = mcts.Search(GamePosition(), &timing);
    CHECK(stats.size() == kActionCount);
    CHECK(timing.playouts == 400);
    CHECK(timing.nodes_allocated >= kActionCount + 1);
    const int total_visits = std::accumulate(
        stats.begin(), stats.end(), 0,
        [](int sum, const MoveStats& m) { return sum + m.visits; });
    CHECK(total_visits == 400);

    SearchOptions win_opts = opts;
    win_opts.playouts = 2000;
    MCTS win_mcts(win_opts, 777);
    const auto win_stats = win_mcts.Search(PositionBeforeWin(Player::kBlack));
    const auto best = std::max_element(
        win_stats.begin(), win_stats.end(),
        [](const MoveStats& a, const MoveStats& b) {
          return a.visits < b.visits;
        });
    CHECK(best != win_stats.end());
    CHECK(best->action == ToAction(7, 4));
    CHECK(Near(best->win_rate, 1.0f));

    SearchOptions time_opts = opts;
    time_opts.search_limit = SearchLimit::kThinkTime;
    time_opts.think_time_ms = 20;
    MCTS time_mcts(time_opts, 888);
    SearchTiming time_timing;
    const auto time_stats = time_mcts.Search(GamePosition(), &time_timing);
    CHECK(time_stats.size() == kActionCount);
    CHECK(time_timing.playouts > 0);
  }
}

}  // namespace

int main() {
  const std::pair<const char*, void (*)()> tests[] = {
      {"board rules", BoardRules},
      {"position rules", PositionRules},
      {"game undo and replay", GameUndoAndReplay},
      {"game modes and timers", GameModesAndTimers},
      {"ai configuration", AIConfiguration},
      {"saved game files", SavedGameFiles},
      {"rollout behavior", RolloutBehavior},
      {"mcts search and tactics", MctsSearchAndTactics},
      {"parallel mcts strategies", ParallelMctsStrategies},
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
