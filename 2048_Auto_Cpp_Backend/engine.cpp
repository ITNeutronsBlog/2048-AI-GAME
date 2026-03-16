#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace std;

// Performance Telemetry
uint64_t total_nodes = 0;
uint64_t tt_hits = 0;

// ============================================================================
// BITBOARD UTILITIES
// ============================================================================

typedef uint64_t board_t;

inline uint16_t get_row(board_t board, int r) {
  return (board >> (r * 16)) & 0xFFFF;
}

inline void set_row(board_t &board, int r, uint16_t row_val) {
  board = (board & ~(0xFFFFULL << (r * 16))) | ((uint64_t)row_val << (r * 16));
}

inline uint8_t get_cell(board_t board, int r, int c) {
  return (board >> ((r * 4 + c) * 4)) & 0xF;
}

inline board_t transpose(board_t x) {
  board_t a1 = x & 0xF0F00F0FF0F00F0FULL;
  board_t a2 = x & 0x0000F0F00000F0F0ULL;
  board_t a3 = x & 0x0F0F00000F0F0000ULL;
  board_t a = a1 | (a2 << 12) | (a3 >> 12);
  board_t b1 = a & 0xFF00FF0000FF00FFULL;
  board_t b2 = a & 0x00FF00FF00000000ULL;
  board_t b3 = a & 0x00000000FF00FF00ULL;
  return b1 | (b2 >> 24) | (b3 << 24);
}

inline int count_empty(board_t board) {
  int count = 0;
  for (int i = 0; i < 16; i++) {
    if (((board >> (i * 4)) & 0xF) == 0)
      count++;
  }
  return count;
}

// ============================================================================
// MOVE TABLES
// ============================================================================

#include "heuristic_table.h"

uint16_t row_left_table[65536];
uint16_t row_right_table[65536];

void init_tables() {
  for (int row = 0; row < 65536; ++row) {
    int line[4] = {(row >> 0) & 0xF, (row >> 4) & 0xF, (row >> 8) & 0xF,
                   (row >> 12) & 0xF};

    // --- Calculate Row Transitions (LEFT) ---
    int i = 0;

    // shift non-zeros to left
    int temp[4] = {0};
    int idx = 0;
    for (int k = 0; k < 4; k++)
      if (line[k] != 0)
        temp[idx++] = line[k];

    // merge
    int new_line[4] = {0, 0, 0, 0};
    idx = 0;
    while (i < 4) {
      if (temp[i] == 0)
        break;
      if (i < 3 && temp[i] == temp[i + 1]) {
        new_line[idx++] = temp[i] + 1;
        i += 2;
      } else {
        new_line[idx++] = temp[i];
        i += 1;
      }
    }

    uint16_t result_left = (new_line[0]) | (new_line[1] << 4) |
                           (new_line[2] << 8) | (new_line[3] << 12);
    row_left_table[row] = result_left;

    // --- Calculate Row Transitions (RIGHT) ---
    int r_line[4] = {line[3], line[2], line[1], line[0]};
    int r_temp[4] = {0};
    idx = 0;
    for (int k = 0; k < 4; k++)
      if (r_line[k] != 0)
        r_temp[idx++] = r_line[k];

    i = 0;
    int r_new[4] = {0};
    idx = 0;
    while (i < 4) {
      if (r_temp[i] == 0)
        break;
      if (i < 3 && r_temp[i] == r_temp[i + 1]) {
        r_new[idx++] = r_temp[i] + 1;
        i += 2;
      } else {
        r_new[idx++] = r_temp[i];
        i += 1;
      }
    }

    uint16_t result_right =
        (r_new[3]) | (r_new[2] << 4) | (r_new[1] << 8) | (r_new[0] << 12);
    row_right_table[row] = result_right;
  }
}

// ============================================================================
// MOVES EXECUTION
// ============================================================================

board_t execute_move_0_left(board_t board) {
  board_t res = 0;
  res |= (board_t)row_left_table[(board >> 0) & 0xFFFF] << 0;
  res |= (board_t)row_left_table[(board >> 16) & 0xFFFF] << 16;
  res |= (board_t)row_left_table[(board >> 32) & 0xFFFF] << 32;
  res |= (board_t)row_left_table[(board >> 48) & 0xFFFF] << 48;
  return res;
}

board_t execute_move_1_right(board_t board) {
  board_t res = 0;
  res |= (board_t)row_right_table[(board >> 0) & 0xFFFF] << 0;
  res |= (board_t)row_right_table[(board >> 16) & 0xFFFF] << 16;
  res |= (board_t)row_right_table[(board >> 32) & 0xFFFF] << 32;
  res |= (board_t)row_right_table[(board >> 48) & 0xFFFF] << 48;
  return res;
}

board_t execute_move_2_up(board_t board) {
  board_t t = transpose(board);
  board_t res = execute_move_0_left(t);
  return transpose(res);
}

board_t execute_move_3_down(board_t board) {
  board_t t = transpose(board);
  board_t res = execute_move_1_right(t);
  return transpose(res);
}

// 0:UP, 1:DOWN, 2:LEFT, 3:RIGHT
board_t execute_move(board_t board, int direction) {
  if (direction == 0)
    return execute_move_2_up(board);
  if (direction == 1)
    return execute_move_3_down(board);
  if (direction == 2)
    return execute_move_0_left(board);
  if (direction == 3)
    return execute_move_1_right(board);
  return board;
}

// ============================================================================
// BOARD-LEVEL 2D HEURISTICS
// ============================================================================

// Snake pattern weights for each corner (16 weights, position index → weight)
static const int SNAKE_TR[16] = {12,13,14,15, 11,10,9,8, 4,5,6,7, 3,2,1,0};
static const int SNAKE_TL[16] = {15,14,13,12, 8,9,10,11, 7,6,5,4, 0,1,2,3};
static const int SNAKE_BR[16] = {3,2,1,0, 4,5,6,7, 11,10,9,8, 12,13,14,15};
static const int SNAKE_BL[16] = {0,1,2,3, 7,6,5,4, 8,9,10,11, 15,14,13,12};

static const int* CORNER_SNAKES[4][4] = {
  {SNAKE_TL, nullptr, nullptr, SNAKE_TR},
  {nullptr, nullptr, nullptr, nullptr},
  {nullptr, nullptr, nullptr, nullptr},
  {SNAKE_BL, nullptr, nullptr, SNAKE_BR},
};

// Find max tile position and value
struct MaxTileInfo {
  int max_log;
  int max_r;
  int max_c;
};

inline MaxTileInfo find_max_tile(board_t board) {
  MaxTileInfo info = {0, 0, 0};
  for (int i = 0; i < 16; i++) {
    int cell = (board >> (i * 4)) & 0xF;
    if (cell > info.max_log) {
      info.max_log = cell;
      info.max_r = i / 4;
      info.max_c = i % 4;
    }
  }
  return info;
}

// --- Heuristic 1: Corner Bonus with Snake Pattern ---
float corner_and_snake_bonus(board_t board) {
  MaxTileInfo m = find_max_tile(board);
  if (m.max_log == 0) return 0.0f;

  bool in_corner = (m.max_r == 0 || m.max_r == 3) && (m.max_c == 0 || m.max_c == 3);

  if (in_corner) {
    // Exponential corner bonus
    float bonus = float(m.max_log) * float(m.max_log) * 15.0f;

    // Snake pattern score for committed corner
    const int* pattern = CORNER_SNAKES[m.max_r][m.max_c];
    if (pattern) {
      float snake = 0.0f;
      for (int i = 0; i < 16; i++) {
        int cell = (board >> (i * 4)) & 0xF;
        if (cell > 0) snake += cell * pattern[i];
      }
      bonus += snake * 0.3f;
    }
    return bonus;
  } else {
    // Catastrophic penalty for non-corner max tile
    int r_dist = min(m.max_r, 3 - m.max_r);
    int c_dist = min(m.max_c, 3 - m.max_c);
    return -float(m.max_log) * float(m.max_log) * 10.0f * (r_dist + c_dist);
  }
}

// --- Heuristic 2: Wall Monotonicity ---
// Rewards strict monotonic ordering along edges from max tile's corner
float wall_monotonicity_bonus(board_t board) {
  MaxTileInfo m = find_max_tile(board);
  if (m.max_log < 7) return 0.0f; // < 128

  bool in_corner = (m.max_r == 0 || m.max_r == 3) && (m.max_c == 0 || m.max_c == 3);
  if (!in_corner) return 0.0f;

  float bonus = 0.0f;
  int row_chain = 0, col_chain = 0;

  // Check horizontal edge from corner
  int prev = m.max_log;
  if (m.max_c == 3) {
    for (int c = 2; c >= 0; c--) {
      int cell = get_cell(board, m.max_r, c);
      if (cell > 0 && cell <= prev) {
        row_chain++;
        if (cell == prev - 1) bonus += float(cell) * 6.0f;  // Perfect chain
        else bonus += float(cell) * 2.0f;
        prev = cell;
      } else {
        if (cell > prev && cell > 0) bonus -= float(cell) * 8.0f;
        break;
      }
    }
  } else { // max_c == 0
    for (int c = 1; c < 4; c++) {
      int cell = get_cell(board, m.max_r, c);
      if (cell > 0 && cell <= prev) {
        row_chain++;
        if (cell == prev - 1) bonus += float(cell) * 6.0f;
        else bonus += float(cell) * 2.0f;
        prev = cell;
      } else {
        if (cell > prev && cell > 0) bonus -= float(cell) * 8.0f;
        break;
      }
    }
  }

  // Check vertical edge from corner
  prev = m.max_log;
  if (m.max_r == 0) {
    for (int r = 1; r < 4; r++) {
      int cell = get_cell(board, r, m.max_c);
      if (cell > 0 && cell <= prev) {
        col_chain++;
        if (cell == prev - 1) bonus += float(cell) * 6.0f;
        else bonus += float(cell) * 2.0f;
        prev = cell;
      } else {
        if (cell > prev && cell > 0) bonus -= float(cell) * 8.0f;
        break;
      }
    }
  } else { // max_r == 3
    for (int r = 2; r >= 0; r--) {
      int cell = get_cell(board, r, m.max_c);
      if (cell > 0 && cell <= prev) {
        col_chain++;
        if (cell == prev - 1) bonus += float(cell) * 6.0f;
        else bonus += float(cell) * 2.0f;
        prev = cell;
      } else {
        if (cell > prev && cell > 0) bonus -= float(cell) * 8.0f;
        break;
      }
    }
  }

  // Extra bonus for long chains
  int total_chain = row_chain + col_chain;
  if (total_chain >= 5) bonus += float(total_chain) * 20.0f;
  else if (total_chain >= 3) bonus += float(total_chain) * 8.0f;

  return bonus;
}

// --- Heuristic 3: Merge Chain Bonus ---
// Rewards descending merge chain along snake path
float merge_chain_bonus(board_t board) {
  MaxTileInfo m = find_max_tile(board);
  if (m.max_log < 7) return 0.0f; // < 128

  float bonus = 0.0f;

  // Horizontal chain from corner
  if (m.max_c == 0 || m.max_c == 3) {
    int prev = m.max_log;
    if (m.max_c == 0) {
      for (int c = 1; c < 4; c++) {
        int cell = get_cell(board, m.max_r, c);
        if (cell > 0 && cell <= prev) {
          bonus += (cell == prev - 1) ? float(cell) * 4.0f : float(cell) * 1.5f;
          prev = cell;
        } else break;
      }
    } else {
      for (int c = 2; c >= 0; c--) {
        int cell = get_cell(board, m.max_r, c);
        if (cell > 0 && cell <= prev) {
          bonus += (cell == prev - 1) ? float(cell) * 4.0f : float(cell) * 1.5f;
          prev = cell;
        } else break;
      }
    }
  }

  // Vertical chain from corner
  if (m.max_r == 0 || m.max_r == 3) {
    int prev = m.max_log;
    if (m.max_r == 0) {
      for (int r = 1; r < 4; r++) {
        int cell = get_cell(board, r, m.max_c);
        if (cell > 0 && cell <= prev) {
          bonus += (cell == prev - 1) ? float(cell) * 4.0f : float(cell) * 1.5f;
          prev = cell;
        } else break;
      }
    } else {
      for (int r = 2; r >= 0; r--) {
        int cell = get_cell(board, r, m.max_c);
        if (cell > 0 && cell <= prev) {
          bonus += (cell == prev - 1) ? float(cell) * 4.0f : float(cell) * 1.5f;
          prev = cell;
        } else break;
      }
    }
  }

  // Snake turn: check second row continuation
  if ((m.max_r == 0 || m.max_r == 3) && (m.max_c == 0 || m.max_c == 3)) {
    int second_r = (m.max_r == 0) ? 1 : 2;
    int first_end_c = 3 - m.max_c;
    int r0_end_val = get_cell(board, m.max_r, first_end_c);
    int r1_start = get_cell(board, second_r, first_end_c);

    if (r1_start > 0 && r1_start <= r0_end_val) {
      int prev = r1_start;
      bonus += float(prev) * 3.0f;
      // Second row goes opposite direction
      if (first_end_c == 0) {
        for (int c = 1; c < 4; c++) {
          int cell = get_cell(board, second_r, c);
          if (cell > 0 && cell <= prev) { bonus += float(cell) * 2.0f; prev = cell; }
          else break;
        }
      } else {
        for (int c = first_end_c - 1; c >= 0; c--) {
          int cell = get_cell(board, second_r, c);
          if (cell > 0 && cell <= prev) { bonus += float(cell) * 2.0f; prev = cell; }
          else break;
        }
      }
    }
  }

  return bonus;
}

// --- Heuristic 4: Adjacency Bonus ---
// Rewards 2nd-highest tile being adjacent to highest
float adjacency_bonus(board_t board) {
  int max_log = 0, max_r = 0, max_c = 0;
  int second_log = 0;

  for (int i = 0; i < 16; i++) {
    int cell = (board >> (i * 4)) & 0xF;
    if (cell > max_log) {
      second_log = max_log;
      max_log = cell;
      max_r = i / 4;
      max_c = i % 4;
    } else if (cell > second_log) {
      second_log = cell;
    }
  }

  if (max_log < 10 || second_log == 0) return 0.0f; // < 1024

  int half_val = max_log - 1;
  int min_dist = 99;
  for (int i = 0; i < 16; i++) {
    int cell = (board >> (i * 4)) & 0xF;
    if (cell == half_val) {
      int r = i / 4, c = i % 4;
      int dist = abs(r - max_r) + abs(c - max_c);
      if (dist < min_dist) min_dist = dist;
    }
  }

  float scale = float(max_log) * 2.0f;
  if (min_dist == 1) return scale * 5.0f;
  if (min_dist == 2) return scale * 1.0f;
  return -scale * 3.0f;
}

// --- Heuristic 5: Isolation Penalty ---
// Penalizes small tiles with no adjacent merge partner or empty neighbor
float isolation_penalty(board_t board) {
  int max_log = 0;
  for (int i = 0; i < 16; i++) {
    int cell = (board >> (i * 4)) & 0xF;
    if (cell > max_log) max_log = cell;
  }
  if (max_log < 9) return 0.0f; // < 512

  int small_threshold = max(max_log / 3, 2);
  int isolated = 0;
  int total_small = 0;

  for (int i = 0; i < 16; i++) {
    int cell = (board >> (i * 4)) & 0xF;
    if (cell == 0 || cell > small_threshold) continue;
    total_small++;

    int r = i / 4, c = i % 4;
    bool has_partner = false;
    static const int dr[] = {-1, 1, 0, 0};
    static const int dc[] = {0, 0, -1, 1};
    for (int d = 0; d < 4; d++) {
      int nr = r + dr[d], nc = c + dc[d];
      if (nr >= 0 && nr < 4 && nc >= 0 && nc < 4) {
        int neighbor = get_cell(board, nr, nc);
        if (neighbor == cell || neighbor == 0) {
          has_partner = true;
          break;
        }
      }
    }
    if (!has_partner) isolated++;
  }

  if (total_small <= 1) return 0.0f;
  float scale = float(max_log) / 10.0f;
  return -float(isolated) * 8.0f * scale;
}

// ============================================================================
// COMBINED BOARD EVALUATION
// ============================================================================

float evaluate_board_fast(board_t board) {
  float score = 0.0f;

  // Part 1: Row + Column heuristics from precomputed tables
  score += ROW0_HEURISTIC_TABLE[(board >> 0) & 0xFFFF];
  score += ROW1_HEURISTIC_TABLE[(board >> 16) & 0xFFFF];
  score += ROW2_HEURISTIC_TABLE[(board >> 32) & 0xFFFF];
  score += ROW3_HEURISTIC_TABLE[(board >> 48) & 0xFFFF];

  board_t t = transpose(board);
  score += COL0_HEURISTIC_TABLE[(t >> 0) & 0xFFFF];
  score += COL1_HEURISTIC_TABLE[(t >> 16) & 0xFFFF];
  score += COL2_HEURISTIC_TABLE[(t >> 32) & 0xFFFF];
  score += COL3_HEURISTIC_TABLE[(t >> 48) & 0xFFFF];

  // Part 2: Board-level 2D heuristics (not precomputable)
  score += corner_and_snake_bonus(board);
  score += wall_monotonicity_bonus(board);
  score += merge_chain_bonus(board);
  score += adjacency_bonus(board);
  score += isolation_penalty(board);

  return score;
}

// ============================================================================
// EXPECTIMAX SEARCH
// ============================================================================

// High performance flat array Transposition Table
constexpr size_t TT_SIZE = 16777216; // 16M entries, ~380MB RAM
struct TTEntry {
  board_t board;
  int depth;
  float value;
  bool is_max_node;
};
TTEntry *tt;

float expectimax(board_t board, int depth, bool is_max_node, double deadline) {
  total_nodes++;

  // Time check on max nodes at depth >= 2
  if (depth >= 2 && is_max_node) {
    auto now = chrono::high_resolution_clock::now();
    double current_time =
        chrono::duration<double, std::milli>(now.time_since_epoch()).count();
    if (current_time > deadline) {
      return evaluate_board_fast(board);
    }
  }

  if (depth <= 0) {
    return evaluate_board_fast(board);
  }

  // TT Lookup: Fibonacci Hashing
  size_t idx = (board * 0x9E3779B97F4A7C15ULL) & (TT_SIZE - 1);
  if (tt[idx].board == board && tt[idx].depth >= depth &&
      tt[idx].is_max_node == is_max_node) {
    tt_hits++;
    return tt[idx].value;
  }

  if (is_max_node) {
    float max_val = -1e9;

    for (int d = 0; d < 4; d++) {
      board_t new_board = execute_move(board, d);
      if (new_board != board) {
        float val = expectimax(new_board, depth - 1, false, deadline);
        if (val > max_val)
          max_val = val;
      }
    }

    if (max_val == -1e9) {
      max_val = evaluate_board_fast(board) - 100000.0f; // Game over penalty
    }

    tt[idx] = {board, depth, max_val, true};
    return max_val;
  } else {
    // Chance node
    int empty_cells[16];
    int num_empty = 0;
    for (int i = 0; i < 16; i++) {
      if (((board >> (i * 4)) & 0xF) == 0) {
        empty_cells[num_empty++] = i;
      }
    }

    if (num_empty == 0) {
      float score = evaluate_board_fast(board);
      tt[idx] = {board, depth, score, false};
      return score;
    }

    float expected_val = 0.0f;
    float prob = 1.0f / num_empty;

    // Star-max pruning: skip tile-4 when board is spacious at shallow depth
    bool skip_4 = (depth <= 2 && num_empty >= 6);

    // Probability pruning: if individual cell contributes < 1%,
    // use shallow evaluation instead of full recursion
    bool use_shallow = (num_empty >= 10 && depth <= 2);

    for (int j = 0; j < num_empty; j++) {
      int i = empty_cells[j];

      if (use_shallow) {
        // Quick shallow eval — avoid branching explosion
        board_t b2 = board | (1ULL << (i * 4));
        expected_val += prob * evaluate_board_fast(b2);
        continue;
      }

      board_t b2 = board | (1ULL << (i * 4));
      float val2 = expectimax(b2, depth - 1, true, deadline);

      if (skip_4) {
        expected_val += prob * val2;
      } else {
        board_t b4 = board | (2ULL << (i * 4));
        float val4 = expectimax(b4, depth - 1, true, deadline);
        expected_val += prob * (0.9f * val2 + 0.1f * val4);
      }
    }

    tt[idx] = {board, depth, expected_val, false};
    return expected_val;
  }
}

// ============================================================================
// EXTERN C BINDINGS (PYTHON INTERFACE)
// ============================================================================

extern "C" {

void init_engine() {
  init_tables();
  tt = new TTEntry[TT_SIZE];
  memset(tt, 0, sizeof(TTEntry) * TT_SIZE);
}

void clear_tt() {
  memset(tt, 0, sizeof(TTEntry) * TT_SIZE);
}

int get_best_move(uint64_t board, int time_limit_ms, int min_depth = 3) {
  auto start = chrono::high_resolution_clock::now();
  double deadline =
      chrono::duration<double, std::milli>(start.time_since_epoch()).count() +
      time_limit_ms;

  total_nodes = 0;
  tt_hits = 0;

  int best_move = -1;
  float final_scores[4] = {-1e9f, -1e9f, -1e9f, -1e9f};

  // 1-ply move ordering: evaluate all moves at depth 0 first
  struct MoveEval { int dir; float score; };
  MoveEval move_order[4];
  int num_valid = 0;

  for (int d = 0; d < 4; d++) {
    board_t nb = execute_move(board, d);
    if (nb != board) {
      move_order[num_valid] = {d, evaluate_board_fast(nb)};
      num_valid++;
    }
  }

  // Sort by fast eval (best first) — improves TT hit rate
  for (int i = 0; i < num_valid - 1; i++) {
    for (int j = i + 1; j < num_valid; j++) {
      if (move_order[j].score > move_order[i].score) {
        swap(move_order[i], move_order[j]);
      }
    }
  }

  // Iterative deepening with time budget
  for (int depth = min_depth; depth <= 20; depth++) {
    auto now = chrono::high_resolution_clock::now();
    double current_time =
        chrono::duration<double, std::milli>(now.time_since_epoch()).count();
    if (current_time > deadline && depth > min_depth) {
      break;
    }

    float iter_scores[4] = {-1e9f, -1e9f, -1e9f, -1e9f};
    int iter_best = -1;
    float max_val = -1e9f;
    bool completed = true;

    for (int mi = 0; mi < num_valid; mi++) {
      int d = move_order[mi].dir;
      board_t nb = execute_move(board, d);
      iter_scores[d] = expectimax(nb, depth - 1, false, deadline);
      if (iter_scores[d] > max_val) {
        max_val = iter_scores[d];
        iter_best = d;
      }

      auto check = chrono::high_resolution_clock::now();
      if (chrono::duration<double, std::milli>(check.time_since_epoch())
              .count() > deadline && depth > min_depth) {
        completed = false;
        break;
      }
    }

    if (completed || depth == min_depth) {
      best_move = iter_best;
      for (int i = 0; i < 4; i++)
        final_scores[i] = iter_scores[i];

      // Update move ordering for next iteration
      for (int mi = 0; mi < num_valid; mi++) {
        move_order[mi].score = final_scores[move_order[mi].dir];
      }
      for (int i = 0; i < num_valid - 1; i++) {
        for (int j = i + 1; j < num_valid; j++) {
          if (move_order[j].score > move_order[i].score) {
            swap(move_order[i], move_order[j]);
          }
        }
      }
    }
  }

  return best_move;
}
}
