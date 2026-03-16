import ctypes
import os
import numpy as np

# Load the compiled shared library
_lib_path = os.path.join(os.path.dirname(__file__), '2048_engine.so')
try:
    _engine = ctypes.CDLL(_lib_path)
except OSError as e:
    raise RuntimeError(f"Could not load C++ engine from {_lib_path}. Did you run 'make'? Error: {e}")

# Define the C function interfaces
_engine.init_engine.argtypes = []
_engine.init_engine.restype = None

_engine.clear_tt.argtypes = []
_engine.clear_tt.restype = None

_engine.get_best_move.argtypes = [ctypes.c_uint64, ctypes.c_int, ctypes.c_int]
_engine.get_best_move.restype = ctypes.c_int

# Initialize the heuristic tables and transposition table in C++
_engine.init_engine()

# Helper: Convert 4x4 numpy grid or 2D list to 64-bit integer bitboard
def grid_to_bitboard(grid) -> int:
    board: int = 0
    for r in range(4):
        for c in range(4):
            val = int(grid[r][c])
            if val > 0:
                # Calculate log2(val)
                log_val = val.bit_length() - 1
                shift = (r * 4 + c) * 4
                board |= (log_val & 0xF) << shift
    return board

# Helper: Convert 64-bit integer bitboard back to 4x4 numpy grid
def bitboard_to_grid(board: int) -> np.ndarray:
    grid = np.zeros((4, 4), dtype=int)
    for r in range(4):
        for c in range(4):
            val = (board >> ((r * 4 + c) * 4)) & 0xF
            if val > 0:
                grid[r][c] = 1 << val
    return grid

# Time budgets per move (milliseconds) — tuned for C++ speed
# C++ is ~1000x faster than Python, so we can afford deep searches
# Data analysis: depth 7→56K avg, depth 9→71K avg — more time = higher scores
TIME_BUDGET_EARLY = 50       # < 1024 tile (extremely fast)
TIME_BUDGET_MID = 200        # 1024-2047
TIME_BUDGET_LATE = 500       # 2048-4095
TIME_BUDGET_ENDGAME = 3000   # 4096+ (deep search — was 2000)
TIME_BUDGET_CRITICAL = 8000  # ≤ 2 empty cells at high tiles (was 5000)
TIME_BUDGET_EMERGENCY = 12000 # 0-1 empty cells at 4096+ (was 10000)

def get_best_move(grid: np.ndarray, time_budget: int = None, min_depth: int = 3) -> int:
    """
    Main interface to get the best move using the C++ Expectimax engine.
    Compatible drop-in replacement for expectimax.get_best_move.
    
    Args:
        grid: 4x4 numpy array or lists representing the board state.
        time_budget: Max time to search in milliseconds. If None, auto-calculated.
        min_depth: Minimum depth to search before returning.
        
    Returns:
        direction (0: UP, 1: DOWN, 2: LEFT, 3: RIGHT)
    """
    if time_budget is None:
        # Auto-calculate based on game state
        max_tile = np.max(grid)
        empty_cells = np.count_nonzero(grid == 0)
        
        if max_tile >= 4096:
            if empty_cells <= 1:
                time_budget = TIME_BUDGET_EMERGENCY
            elif empty_cells <= 2:
                time_budget = TIME_BUDGET_CRITICAL
            else:
                time_budget = TIME_BUDGET_ENDGAME
        elif max_tile >= 2048:
            time_budget = TIME_BUDGET_LATE
        elif max_tile >= 1024:
            time_budget = TIME_BUDGET_MID
        else:
            time_budget = TIME_BUDGET_EARLY

    board_int = grid_to_bitboard(grid)
    
    # Call C++ engine
    best_move = _engine.get_best_move(board_int, time_budget, min_depth)
    
    # If the C++ engine failed to find a move (e.g. game over or timeout at depth 0)
    # return a fallback move or None
    if best_move < 0 or best_move > 3:
        return None
        
    return best_move

def clear_transposition_table():
    """Clear the C++ transposition table cache."""
    _engine.clear_tt()
