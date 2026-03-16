#include <chrono>
#include <cstdlib>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace std;

// ============================================================================
// CONFIGURATION & WEIGHTS
// ============================================================================

struct AIConfig {
  float weight_empty = 270.0f;
  float weight_smooth = 40.0f;
  float weight_monotonic = 2.0f;
  float weight_corner = 200.0f;
  float penalty_up = 1000.0f;
  int base_depth = 3;

  // Snake pattern heavily biased toward bottom-left (3,0)
  const float SNAKE_WEIGHTS[4][4] = {{0.1f, 0.2f, 0.3f, 0.4f},
                                     {0.8f, 0.7f, 0.6f, 0.5f},
                                     {1.0f, 2.0f, 3.0f, 4.0f},
                                     {15.0f, 10.0f, 7.0f, 5.0f}};
};

enum Direction { UP = 0, DOWN = 1, LEFT = 2, RIGHT = 3 };
const string DIR_NAMES[] = {"UP", "DOWN", "LEFT", "RIGHT"};

// ============================================================================
// OPTIMIZED BITBOARD ROW PRECOMPUTATION
// ============================================================================

uint16_t row_left_table[65536];
uint16_t row_right_table[65536];

void init_tables() {
  for (int row = 0; row < 65536; ++row) {
    int line[4] = {(row >> 0) & 0xF, (row >> 4) & 0xF, (row >> 8) & 0xF,
                   (row >> 12) & 0xF};

    // Left Shift Merge
    int outL[4] = {0};
    int idxL = 0;
    bool merged_lastL = false;
    for (int i = 0; i < 4; i++) {
      if (line[i] != 0) {
        if (idxL > 0 && outL[idxL - 1] == line[i] && !merged_lastL) {
          outL[idxL - 1]++;
          merged_lastL = true;
        } else {
          outL[idxL++] = line[i];
          merged_lastL = false;
        }
      }
    }
    row_left_table[row] =
        (outL[0] << 0) | (outL[1] << 4) | (outL[2] << 8) | (outL[3] << 12);

    // Right Shift Merge
    int outR[4] = {0};
    int idxR = 3;
    bool merged_lastR = false;
    for (int i = 3; i >= 0; i--) {
      if (line[i] != 0) {
        if (idxR < 3 && outR[idxR + 1] == line[i] && !merged_lastR) {
          outR[idxR + 1]++;
          merged_lastR = true;
        } else {
          outR[idxR--] = line[i];
          merged_lastR = false;
        }
      }
    }
    row_right_table[row] =
        (outR[0] << 0) | (outR[1] << 4) | (outR[2] << 8) | (outR[3] << 12);
  }
}

// Include the precomputed heuristic tables
#include "2048_Auto_Cpp_Backend/heuristic_table.h"

// ============================================================================
// GAME BOARD (Bitboard Implementation)
// ============================================================================

class Board {
public:
  uint64_t state;

  Board() : state(0) {}
  Board(uint64_t s) : state(s) {}

  // 0 = 0, 1 = 2, 2 = 4, 3 = 8 ... (stores log2 values)
  int get(int r, int c) const { return (state >> ((r * 4 + c) * 4)) & 0xF; }

  int get_real_val(int r, int c) const {
    int v = get(r, c);
    return (v == 0) ? 0 : (1 << v);
  }

  void set(int r, int c, int val_log2) {
    int shift = (r * 4 + c) * 4;
    state &= ~(0xFULL << shift);
    state |= ((uint64_t)val_log2 << shift);
  }

  uint16_t extract_col(int c) const {
    uint16_t res = 0;
    res |= ((state >> (c * 4 + 0)) & 0xF) << 0;
    res |= ((state >> (c * 4 + 16)) & 0xF) << 4;
    res |= ((state >> (c * 4 + 32)) & 0xF) << 8;
    res |= ((state >> (c * 4 + 48)) & 0xF) << 12;
    return res;
  }

  void set_col(int c, uint16_t col) {
    uint64_t mask = ~(0x000F000F000F000FULL << (c * 4));
    state &= mask;
    state |= ((uint64_t)(col & 0xF) << (c * 4 + 0));
    state |= ((uint64_t)((col >> 4) & 0xF) << (c * 4 + 16));
    state |= ((uint64_t)((col >> 8) & 0xF) << (c * 4 + 32));
    state |= ((uint64_t)((col >> 12) & 0xF) << (c * 4 + 48));
  }

  Board execute_move(Direction dir) const {
    Board b(state);
    if (dir == LEFT) {
      b.state = 0;
      b.state |= (uint64_t)row_left_table[(state >> 0) & 0xFFFF] << 0;
      b.state |= (uint64_t)row_left_table[(state >> 16) & 0xFFFF] << 16;
      b.state |= (uint64_t)row_left_table[(state >> 32) & 0xFFFF] << 32;
      b.state |= (uint64_t)row_left_table[(state >> 48) & 0xFFFF] << 48;
    } else if (dir == RIGHT) {
      b.state = 0;
      b.state |= (uint64_t)row_right_table[(state >> 0) & 0xFFFF] << 0;
      b.state |= (uint64_t)row_right_table[(state >> 16) & 0xFFFF] << 16;
      b.state |= (uint64_t)row_right_table[(state >> 32) & 0xFFFF] << 32;
      b.state |= (uint64_t)row_right_table[(state >> 48) & 0xFFFF] << 48;
    } else if (dir == UP) {
      for (int c = 0; c < 4; c++) {
        uint16_t col = extract_col(c);
        b.set_col(c, row_left_table[col]);
      }
    } else if (dir == DOWN) {
      for (int c = 0; c < 4; c++) {
        uint16_t col = extract_col(c);
        b.set_col(c, row_right_table[col]);
      }
    }
    return b;
  }

  int get_empty_count() const {
    int count = 0;
    for (int i = 0; i < 16; i++) {
      if (((state >> (i * 4)) & 0xF) == 0)
        count++;
    }
    return count;
  }

  int get_max_val() const {
    int m = 0;
    for (int i = 0; i < 16; i++) {
      int v = (state >> (i * 4)) & 0xF;
      if (v > m)
        m = v;
    }
    return (m == 0) ? 0 : (1 << m);
  }

  vector<int> get_empty_cells() const {
    vector<int> cells;
    for (int i = 0; i < 16; i++) {
      if (((state >> (i * 4)) & 0xF) == 0)
        cells.push_back(i);
    }
    return cells;
  }

  void spawn_random() {
    vector<int> empty = get_empty_cells();
    if (empty.empty())
      return;
    int idx = empty[rand() % empty.size()];
    int val_log2 = (rand() % 10 < 9) ? 1 : 2; // 90% 2, 10% 4
    state |= ((uint64_t)val_log2 << (idx * 4));
  }

  bool is_game_over() const {
    if (get_empty_count() > 0)
      return false;
    for (int d = 0; d < 4; d++) {
      if (execute_move((Direction)d).state != state)
        return false;
    }
    return true;
  }

  void print() const {
    cout << "+-------------------+\n";
    for (int r = 0; r < 4; ++r) {
      cout << "|";
      for (int c = 0; c < 4; ++c) {
        int v = get_real_val(r, c);
        if (v == 0)
          cout << setw(4) << ".";
        else
          cout << setw(4) << v;
        cout << " ";
      }
      cout << "|\n";
    }
    cout << "+-------------------+\n";
  }
};

// ============================================================================
// AI PLAYER (Expectimax & Heuristics)
// ============================================================================

class AI {
  AIConfig config;

  float evaluate(const Board &b) const {
    if (b.get_empty_count() == 0 && b.is_game_over())
      return -1e9f; // Death penalty

    float score = 0.0f;
    uint64_t state = b.state;

    // Rows
    score += ROW0_HEURISTIC_TABLE[(state >> 0) & 0xFFFF];
    score += ROW1_HEURISTIC_TABLE[(state >> 16) & 0xFFFF];
    score += ROW2_HEURISTIC_TABLE[(state >> 32) & 0xFFFF];
    score += ROW3_HEURISTIC_TABLE[(state >> 48) & 0xFFFF];

    // Transpose for Cols
    uint64_t a1 = state & 0xF0F00F0FF0F00F0FULL;
    uint64_t a2 = state & 0x0000F0F00000F0F0ULL;
    uint64_t a3 = state & 0x0F0F00000F0F0000ULL;
    uint64_t a = a1 | (a2 << 12) | (a3 >> 12);
    uint64_t b1 = a & 0xFF00FF0000FF00FFULL;
    uint64_t b2 = a & 0x00FF00FF00000000ULL;
    uint64_t b3 = a & 0x00000000FF00FF00ULL;
    uint64_t t = b1 | (b2 >> 24) | (b3 << 24);

    // Cols
    score += COL0_HEURISTIC_TABLE[(t >> 0) & 0xFFFF];
    score += COL1_HEURISTIC_TABLE[(t >> 16) & 0xFFFF];
    score += COL2_HEURISTIC_TABLE[(t >> 32) & 0xFFFF];
    score += COL3_HEURISTIC_TABLE[(t >> 48) & 0xFFFF];

    return score;
  }

  float expectimax(const Board &board, int depth, bool is_max) {
    if (depth == 0)
      return evaluate(board);

    if (is_max) {
      float max_score = -1e9f;
      int valid_moves = 0;

      // Two-Direction Preference: Ordered to prefer LEFT/DOWN to aid pruning
      Direction dirs[4] = {LEFT, DOWN, RIGHT, UP};

      for (int i = 0; i < 4; i++) {
        Board nb = board.execute_move(dirs[i]);
        if (nb.state != board.state) {
          valid_moves++;
          float score = expectimax(nb, depth - 1, false);

          // Penalize UP moves unless absolutely necessary
          if (dirs[i] == UP) {
            score -= config.penalty_up;
          }

          if (score > max_score)
            max_score = score;
        }
      }
      if (valid_moves == 0)
        return evaluate(board); // Game over
      return max_score;
    } else {
      // Chance node (spawn random tile)
      vector<int> empty = board.get_empty_cells();
      if (empty.empty())
        return evaluate(board);

      float expected_score = 0;
      float prob = 1.0f / empty.size();
      for (int idx : empty) {
        // Spawn 2 (90% chance)
        Board b2 = board;
        b2.state |= ((uint64_t)1 << (idx * 4));
        expected_score += prob * 0.9f * expectimax(b2, depth - 1, true);

        // Spawn 4 (10% chance)
        Board b4 = board;
        b4.state |= ((uint64_t)2 << (idx * 4));
        expected_score += prob * 0.1f * expectimax(b4, depth - 1, true);
      }
      return expected_score;
    }
  }

public:
  Direction get_best_move(const Board &board) {
    int empty_count = board.get_empty_count();

    // Dynamic Depth Increase
    int depth = config.base_depth;
    if (empty_count < 5)
      depth++; // Go 1 level deeper when board fills up
    if (empty_count < 3)
      depth++; // Go another level deeper in extreme danger

    Direction best_dir = UP;
    float max_score = -1e9f;

    // Two-Direction Preference Order
    Direction dirs[4] = {LEFT, DOWN, RIGHT, UP};

    for (int i = 0; i < 4; i++) {
      Board nb = board.execute_move(dirs[i]);
      if (nb.state != board.state) {
        // Determine branch value
        float score = expectimax(nb, depth - 1, false);

        // Root-level penalization for UP
        if (dirs[i] == UP) {
          score -= config.penalty_up;
        }

        if (score > max_score) {
          max_score = score;
          best_dir = dirs[i];
        }
      }
    }
    return best_dir;
  }
};

// ============================================================================
// GAME MANAGER
// ============================================================================

class Game {
  Board board;
  AI ai;
  int moves;

public:
  Game() : moves(0) {
    srand(time(0));
    board.spawn_random();
    board.spawn_random();

    cout << "2048 AI Initialized" << endl;
    cout << "Strategy: Corner (bottom-left), Monotonic Snake, UP penalty, "
            "Empty cells max"
         << endl;
  }

  void play() {
    cout << "\nStarting Game State:" << endl;
    board.print();

    auto start_time = chrono::high_resolution_clock::now();

    while (!board.is_game_over()) {
      Direction dir = ai.get_best_move(board);

      Board next_board = board.execute_move(dir);
      if (next_board.state == board.state) {
        cout << "Fatal Error: AI selected an invalid move!" << endl;
        break;
      }

      board = next_board;
      board.spawn_random();
      moves++;

      cout << "\nMove " << moves << " -> " << DIR_NAMES[dir] << endl;
      board.print();
    }

    auto end_time = chrono::high_resolution_clock::now();
    double total_seconds =
        chrono::duration<double>(end_time - start_time).count();

    cout << "\n=============================================" << endl;
    cout << "GAME OVER!" << endl;
    cout << "Max Tile Achieved: " << board.get_max_val() << endl;
    cout << "Total Moves: " << moves << endl;
    cout << "Time Elapsed: " << fixed << setprecision(2) << total_seconds << "s"
         << endl;
    cout << "Speed: " << (moves / total_seconds) << " moves/sec" << endl;
    cout << "=============================================" << endl;
  }
};

int main() {
  // 1. Initialize bitboard shift tables for O(1) row merging
  init_tables();

  // 2. Run simulation
  Game game;
  game.play();

  return 0;
}
