#include <cstdlib>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <vector>

// Directly include the high-performance bitboard engine
#include "engine.cpp"

void print_board(board_t board) {
  std::cout << "+-------------------+\n";
  for (int r = 0; r < 4; ++r) {
    std::cout << "|";
    for (int c = 0; c < 4; ++c) {
      int v = get_cell(board, r, c);
      if (v == 0)
        std::cout << std::setw(4) << ".";
      else
        std::cout << std::setw(4) << (1 << v);
      std::cout << " ";
    }
    std::cout << "|\n";
  }
  std::cout << "+-------------------+\n";
}

board_t spawn_random(board_t board) {
  std::vector<int> empty;
  for (int i = 0; i < 16; i++) {
    if (((board >> (i * 4)) & 0xF) == 0) {
      empty.push_back(i);
    }
  }
  if (empty.empty())
    return board;
  int idx = empty[rand() % empty.size()];
  int val_log2 = (rand() % 10 < 9) ? 1 : 2; // 90% 2, 10% 4
  board |= ((uint64_t)val_log2 << (idx * 4));
  return board;
}

bool is_game_over(board_t board) {
  if (count_empty(board) > 0)
    return false;
  for (int d = 0; d < 4; d++) {
    if (execute_move(board, d) != board)
      return false;
  }
  return true;
}

int main() {
  srand(time(0));
  std::cout << "=============================================\n";
  std::cout << "C++ Native Engine (80M Nodes/sec) - CLI Mode\n";
  std::cout << "=============================================\n";

  // Initialize the engine (loads heuristic tables and allocates Transposition
  // Table)
  init_engine();

  board_t board = 0;
  board = spawn_random(board);
  board = spawn_random(board);

  std::cout << "\nStarting Game State:\n";
  print_board(board);

  int moves = 0;
  auto start_time = std::chrono::high_resolution_clock::now();

  const std::string DIR_NAMES[] = {"UP", "DOWN", "LEFT", "RIGHT"};

  while (!is_game_over(board)) {
    // Clear TT to prevent staleness across long games if necessary
    // clear_tt();

    int empty = count_empty(board);
    int max_val = 0;
    for (int i = 0; i < 16; i++) {
      int v = (board >> (i * 4)) & 0xF;
      if (v > max_val)
        max_val = v;
    }

    // Dynamic Time Budgets mapping exactly to Python integration
    int time_budget = 50;
    if (max_val >= 12) { // 4096+
      if (empty <= 1)
        time_budget = 10000;
      else if (empty <= 2)
        time_budget = 5000;
      else
        time_budget = 2000;
    } else if (max_val >= 11) { // 2048
      time_budget = 500;
    } else if (max_val >= 10) { // 1024
      time_budget = 200;
    }

    int best_move = get_best_move(board, time_budget, 3);

    if (best_move < 0 || best_move > 3) {
      std::cout << "Engine resigned or timed out!" << std::endl;
      break;
    }

    board_t next_board = execute_move(board, best_move);
    if (next_board == board) {
      // Engine fallback failure
      bool found = false;
      for (int d = 0; d < 4; d++) {
        next_board = execute_move(board, d);
        if (next_board != board) {
          best_move = d;
          found = true;
          break;
        }
      }
      if (!found)
        break; // truly game over
    }

    board = next_board;
    board = spawn_random(board);
    moves++;

    std::cout << "\nMove " << moves << " -> " << DIR_NAMES[best_move]
              << " (Budget: " << time_budget << "ms)\n";
    print_board(board);
  }

  auto end_time = std::chrono::high_resolution_clock::now();
  double total_seconds =
      std::chrono::duration<double>(end_time - start_time).count();

  int max_val = 0;
  for (int i = 0; i < 16; i++) {
    int v = (board >> (i * 4)) & 0xF;
    if (v > max_val)
      max_val = v;
  }

  std::cout << "\n=============================================\n";
  std::cout << "GAME OVER!\n";
  std::cout << "Max Tile Achieved: " << (1 << max_val) << "\n";
  std::cout << "Total Moves: " << moves << "\n";
  std::cout << "Time Elapsed: " << total_seconds << "s\n";
  std::cout << "Speed: " << (moves / total_seconds) << " moves/sec\n";
  std::cout << "=============================================\n";

  return 0;
}
