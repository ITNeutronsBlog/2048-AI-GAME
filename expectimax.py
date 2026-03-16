"""
2048 AI Expectimax Algorithm — Enhanced Version
Probability-based tree search with:
  - Bitboard integration for 100x+ speedup
  - Transposition table (depth-aware caching)
  - Iterative deepening with time budget
  - Probability-based pruning for chance nodes
  - Move ordering from previous iteration
  - Evaluates ALL empty cells (no random sampling)

Backward-compatible API:
  - get_best_move(grid, depth=None) -> (direction, move_scores)
  - get_move_analysis(grid, depth=None) -> (analysis_str, best_move)
  - get_adaptive_depth(grid) -> int
"""

import numpy as np
import time
from typing import Dict, Optional, Tuple
from collections import OrderedDict

# Import bitboard engine
from bitboard import (
    board_from_grid, board_to_grid, execute_move,
    count_empty, get_empty_cells, get_max_tile_log,
    get_max_tile_value, set_cell, get_cell,
    is_game_over, evaluate_board_fast
)

# ============================================================
# CONFIGURATION
# ============================================================

# Probability of spawning 2 vs 4
PROB_2 = 0.9
PROB_4 = 0.1

# Penalties
GAME_OVER_PENALTY = -500.0
CORNER_BREAK_PENALTY_BASE = -80.0  # Multiplied by (max_tile_log / 10)

# Transposition table max size (entries)
TT_MAX_SIZE = 500_000

# Time budgets per move (milliseconds) — tuned for Python speed
# Balance between search depth and moves-per-second
TIME_BUDGET_EARLY = 150       # < 1024 tile
TIME_BUDGET_MID = 300         # 1024-2047
TIME_BUDGET_LATE = 500        # 2048-4095
TIME_BUDGET_ENDGAME = 800     # 4096+
TIME_BUDGET_CRITICAL = 1200   # ≤ 2 empty cells at high tiles
TIME_BUDGET_EMERGENCY = 1500  # 0-1 empty cells at 4096+

# Probability pruning threshold
# Skip chance branches contributing less than this fraction
PROB_PRUNE_THRESHOLD = 0.001

# Depth limits
MIN_DEPTH = 3
MAX_DEPTH = 10


# ============================================================
# TRANSPOSITION TABLE
# ============================================================

class TranspositionTable:
    """
    Depth-aware transposition table using LRU eviction.
    Key: (board, is_max_node)
    Value: (depth, score)
    
    A cached result is only used if its depth >= requested depth.
    """
    
    def __init__(self, max_size: int = TT_MAX_SIZE):
        self._table: OrderedDict = OrderedDict()
        self._max_size = max_size
        self.hits = 0
        self.misses = 0
    
    def lookup(self, board: int, depth: int, is_max: bool) -> Optional[float]:
        """Look up a board state. Returns score if found with sufficient depth."""
        key = (board, is_max)
        entry = self._table.get(key)
        if entry is not None:
            cached_depth, cached_score = entry
            if cached_depth >= depth:
                self.hits += 1
                # Move to end (most recently used)
                self._table.move_to_end(key)
                return cached_score
        self.misses += 1
        return None
    
    def store(self, board: int, depth: int, is_max: bool, score: float):
        """Store a board evaluation result."""
        key = (board, is_max)
        existing = self._table.get(key)
        if existing is not None:
            # Only overwrite if new depth is greater
            if depth > existing[0]:
                self._table[key] = (depth, score)
                self._table.move_to_end(key)
        else:
            self._table[key] = (depth, score)
            # Evict oldest entries if over capacity
            while len(self._table) > self._max_size:
                self._table.popitem(last=False)
    
    def clear(self):
        """Clear all cached entries."""
        self._table.clear()
        self.hits = 0
        self.misses = 0
    
    @property
    def size(self) -> int:
        return len(self._table)
    
    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0


# Global transposition table (reused across moves)
_transposition_table = TranspositionTable()


# ============================================================
# ADAPTIVE DEPTH & TIME BUDGET
# ============================================================

def get_adaptive_depth(grid: np.ndarray) -> int:
    """
    Returns appropriate BASE search depth based on game phase.
    With iterative deepening, this is the minimum depth — actual
    depth may be higher if time budget allows.
    
    Phases:
    - EARLY (< 1024):  Depth 4
    - MID (1024-2047):  Depth 5
    - LATE (2048-4095): Depth 5
    - ENDGAME (4096+):  Depth 6
    
    Dynamic: +1 when ≤ 2 empty cells (critical board state)
    """
    max_tile = int(np.max(grid))
    empty_count = int(np.sum(grid == 0))
    
    # Deeper search with hybrid eval:
    # Full numpy eval at leaf nodes (quality), bitboard fast for pruned nodes (speed)
    if max_tile >= 4096:
        base = 7
    elif max_tile >= 2048:
        base = 6
    elif max_tile >= 1024:
        base = 5
    else:
        base = 5
    
    # Critical situation boost
    if max_tile >= 4096:
        if empty_count <= 1:
            base += 2   # Emergency: deeper to find escape
        elif empty_count <= 3:
            base += 1
    elif max_tile >= 2048:
        if empty_count <= 2:
            base += 1
    elif max_tile >= 1024 and empty_count <= 2:
        base += 1
    
    return min(base, MAX_DEPTH)


def _get_time_budget(board: int) -> float:
    """Get time budget in seconds for the current board state."""
    max_tile_log = get_max_tile_log(board)
    empty = count_empty(board)
    
    if max_tile_log >= 12:  # 4096+
        if empty <= 1:
            return TIME_BUDGET_EMERGENCY / 1000.0  # 600ms
        elif empty <= 2:
            return TIME_BUDGET_CRITICAL / 1000.0   # 500ms
        return TIME_BUDGET_ENDGAME / 1000.0
    elif max_tile_log >= 11:  # 2048
        if empty <= 2:
            return TIME_BUDGET_CRITICAL / 1000.0
        return TIME_BUDGET_LATE / 1000.0
    elif max_tile_log >= 10:  # 1024
        return TIME_BUDGET_MID / 1000.0
    else:
        return TIME_BUDGET_EARLY / 1000.0


# ============================================================
# CORNER LOCK CHECK
# ============================================================

def _would_break_corner(board: int, direction: int) -> bool:
    """
    Check if a move would cause the max tile to leave the top-right corner (0,3).
    The target corner is position 3 in flat index (row 0, col 3).
    Active from tile >= 1024 (earlier protection against drift).
    """
    max_log = get_max_tile_log(board)
    if max_log < 10:  # < 1024
        return False
    
    # Check if max tile is currently in top-right corner (position 3)
    target_pos = 3  # row 0, col 3 in flat index
    max_val = 0
    max_pos = -1
    for i in range(16):
        cell = (board >> (i * 4)) & 0xF
        if cell > max_val:
            max_val = cell
            max_pos = i
    
    if max_pos != target_pos:
        return False  # Not in target corner, can't break it
    
    # Simulate the move
    new_board, _, changed = execute_move(board, direction)
    if not changed:
        return False
    
    # Check if max tile is still in the same position
    new_max_val = 0
    new_max_pos = -1
    for i in range(16):
        cell = (new_board >> (i * 4)) & 0xF
        if cell > new_max_val:
            new_max_val = cell
            new_max_pos = i
    
    return new_max_pos != max_pos


# ============================================================
# EXPECTIMAX SEARCH (Bitboard-Based)
# ============================================================

def _expectimax(board: int, depth: int, is_max_node: bool,
                tt: TranspositionTable, deadline: float) -> float:
    """
    Expectimax search using bitboard representation.
    Uses evaluate_board_fast() for ALL evaluations (no numpy conversion).
    
    Args:
        board: 64-bit bitboard
        depth: remaining search depth
        is_max_node: True for player's turn, False for chance node
        tt: transposition table
        deadline: absolute time when search should stop
    
    Returns:
        Expected heuristic value of the board state.
    """
    # Check for game over
    if is_game_over(board):
        return GAME_OVER_PENALTY
    
    # Leaf node: return fast bitboard evaluation (no numpy!)
    if depth <= 0:
        return evaluate_board_fast(board)
    
    # Time check (every node is too expensive, check periodically)
    if depth >= 2 and time.time() > deadline:
        return evaluate_board_fast(board)
    
    # Check transposition table
    cached = tt.lookup(board, depth, is_max_node)
    if cached is not None:
        return cached
    
    if is_max_node:
        # MAXIMIZER: try all 4 moves, pick the best
        max_value = float('-inf')
        
        for direction in range(4):
            new_board, score, changed = execute_move(board, direction)
            if changed:
                value = _expectimax(new_board, depth - 1, False, tt, deadline)
                max_value = max(max_value, value)
        
        if max_value == float('-inf'):
            # No valid moves
            max_value = evaluate_board_fast(board)
        
        tt.store(board, depth, True, max_value)
        return max_value
    
    else:
        # CHANCE NODE: evaluate all possible tile spawns
        empty_cells = get_empty_cells(board)
        
        if not empty_cells:
            score = evaluate_board_fast(board)
            tt.store(board, depth, False, score)
            return score
        
        expected_value = 0.0
        num_empty = len(empty_cells)
        prob_per_cell = 1.0 / num_empty
        
        # Smart pruning: skip tile-4 at shallow depths when board is spacious
        skip_tile4 = (depth <= 2 and num_empty >= 6)
        
        for (row, col) in empty_cells:
            # Probability pruning: skip if this cell's contribution is negligible
            if prob_per_cell < PROB_PRUNE_THRESHOLD:
                # Use a quick shallow evaluation instead
                board_2 = set_cell(board, row, col, 1)  # tile value 2
                expected_value += prob_per_cell * evaluate_board_fast(board_2)
                continue
            
            # Spawn a 2 (90% probability)
            board_2 = set_cell(board, row, col, 1)  # log2(2) = 1
            value_2 = _expectimax(board_2, depth - 1, True, tt, deadline)
            
            if skip_tile4:
                # Approximate: treat tile-4 as same as tile-2
                expected_value += prob_per_cell * value_2
            else:
                # Spawn a 4 (10% probability)
                board_4 = set_cell(board, row, col, 2)  # log2(4) = 2
                value_4 = _expectimax(board_4, depth - 1, True, tt, deadline)
                expected_value += prob_per_cell * (PROB_2 * value_2 + PROB_4 * value_4)
        
        tt.store(board, depth, False, expected_value)
        return expected_value


# ============================================================
# PUBLIC API (Backward Compatible)
# ============================================================

def get_best_move(grid: np.ndarray, depth: Optional[int] = None) -> Tuple[Optional[int], Dict[str, Optional[float]]]:
    """
    Find the best move for the current grid state.
    Uses iterative deepening with time budget for optimal depth.
    
    Args:
        grid: 4x4 numpy array with actual tile values
        depth: Search depth (auto-selected if None)
    
    Returns:
        (best_direction, move_scores_dict)
        best_direction: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT, or None
        move_scores_dict: {'UP': score, 'DOWN': score, ...}
    """
    global _transposition_table
    
    board = board_from_grid(grid)
    move_names = ['UP', 'DOWN', 'LEFT', 'RIGHT']
    
    # Determine depth and time budget
    if depth is None:
        base_depth = get_adaptive_depth(grid)
    else:
        base_depth = depth
    
    time_budget = _get_time_budget(board)
    deadline = time.time() + time_budget
    
    # Clear transposition table if it's getting too large
    if _transposition_table.size > TT_MAX_SIZE * 0.9:
        _transposition_table.clear()
    
    best_move = None
    best_value = float('-inf')
    move_scores: Dict[str, Optional[float]] = {}
    
    # Move ordering: do a fast 1-ply evaluation to order moves best-first
    # This improves TT hit rates in iterative deepening
    move_ordering = []
    for direction in range(4):
        new_board, score, changed = execute_move(board, direction)
        if changed:
            fast_score = evaluate_board_fast(new_board)
            move_ordering.append((direction, fast_score))
        else:
            move_ordering.append((direction, float('-inf')))
    move_ordering.sort(key=lambda x: x[1], reverse=True)
    ordered_directions = [d for d, _ in move_ordering]
    
    # Iterative deepening: start from base_depth, increase if time allows
    final_move_scores = {}
    final_best_move = None
    
    for current_depth in range(MIN_DEPTH, base_depth + 3):  # Try up to base + 2
        if time.time() > deadline and current_depth > MIN_DEPTH:
            break  # Time's up, use results from previous depth
        
        iteration_best_move = None
        iteration_best_value = float('-inf')
        iteration_scores = {}
        completed = True
        
        for direction in ordered_directions:
            new_board, score, changed = execute_move(board, direction)
            
            if changed:
                value = _expectimax(new_board, current_depth - 1, False,
                                   _transposition_table, deadline)
                
                iteration_scores[move_names[direction]] = value
                
                if value > iteration_best_value:
                    iteration_best_value = value
                    iteration_best_move = direction
            else:
                iteration_scores[move_names[direction]] = None
            
            # Check time after each direction
            if time.time() > deadline and current_depth > MIN_DEPTH:
                completed = False
                break
        
        # Only use this iteration's results if it completed
        if completed or current_depth == MIN_DEPTH:
            final_move_scores = iteration_scores
            final_best_move = iteration_best_move
    
    return final_best_move, final_move_scores


def get_move_analysis(grid: np.ndarray, depth: Optional[int] = None) -> Tuple[str, Optional[int]]:
    """
    Get detailed analysis of each possible move.
    
    Returns:
        (analysis_string, best_move_direction)
    """
    best_move, move_scores = get_best_move(grid, depth)
    move_names = ['UP', 'DOWN', 'LEFT', 'RIGHT']
    move_arrows = ['↑', '↓', '←', '→']
    
    # Include transposition table stats
    tt = _transposition_table
    lines = [
        f"Move Analysis (TT: {tt.size:,} entries, {tt.hit_rate:.1%} hit rate):"
    ]
    
    for i, (name, arrow) in enumerate(zip(move_names, move_arrows)):
        score = move_scores.get(name)
        if score is not None:
            chosen = " ← BEST" if i == best_move else ""
            lines.append(f"  {arrow} {name}: {score:.4f}{chosen}")
        else:
            lines.append(f"  {arrow} {name}: (invalid)")
    
    return "\n".join(lines), best_move


def get_tt_stats() -> Tuple[int, float]:
    """
    Returns current Transposition Table stats (size, hit_rate).
    """
    global _transposition_table
    return _transposition_table.size, _transposition_table.hit_rate


class GameState:
    """
    Legacy GameState class for backward compatibility.
    Now uses bitboard internally for speed.
    """
    
    def __init__(self, grid, score=0):
        if isinstance(grid, np.ndarray):
            self.grid = grid.copy()
        else:
            self.grid = np.array(grid, dtype=np.int64)
        self.score = score
        self._board = board_from_grid(self.grid)
    
    def copy(self):
        return GameState(self.grid.copy(), self.score)
    
    def get_empty_cells(self):
        return list(zip(*np.where(self.grid == 0)))
    
    def is_game_over(self):
        return is_game_over(self._board)
    
    def move(self, direction):
        new_board, points, changed = execute_move(self._board, direction)
        new_grid = board_to_grid(new_board)
        new_state = GameState(new_grid, self.score + points)
        return new_state, changed, points


def would_move_break_corner(grid, direction):
    """Legacy compatibility wrapper."""
    board = board_from_grid(grid)
    return _would_break_corner(board, direction)
