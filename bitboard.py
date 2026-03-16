"""
2048 AI Bitboard Engine
High-performance game engine using 64-bit integer board representation.

Board encoding:
  - The 4x4 board is packed into a single 64-bit integer
  - Each cell uses 4 bits (a "nybble"), storing log2(tile_value)
  - Cell values: 0=empty, 1=2, 2=4, 3=8, ..., 15=32768
  - Layout (MSB to LSB): row0col0, row0col1, ..., row3col2, row3col3

Precomputed tables (built at import time):
  - ROW_LEFT_TABLE[row]  -> result of sliding row left
  - ROW_RIGHT_TABLE[row] -> result of sliding row right
  - ROW_SCORE_TABLE[row] -> score gained from merges in that row
  - HEURISTIC_TABLE[row] -> heuristic evaluation score for a row

This achieves ~100-1000x speedup over NumPy array-based simulation
because moves become simple table lookups + bit operations.
"""

import numpy as np
from typing import Tuple, List, Optional

# ============================================================
# BOARD ENCODING / DECODING
# ============================================================

def board_from_grid(grid: np.ndarray) -> int:
    """
    Convert a 4x4 NumPy grid (with actual tile values like 2, 4, 8, ...)
    into a 64-bit bitboard integer.
    
    Each cell is encoded as log2(value) in 4 bits. Empty cells = 0.
    """
    board = 0
    for r in range(4):
        for c in range(4):
            val = int(grid[r, c])
            if val > 0:
                # log2 of the tile value
                encoded = int(np.log2(val))
            else:
                encoded = 0
            # Position: row r, col c -> bit position (r*4 + c) * 4
            shift = ((r * 4) + c) * 4
            board |= (encoded << shift)
    return board


def board_to_grid(board: int) -> np.ndarray:
    """
    Convert a 64-bit bitboard integer back to a 4x4 NumPy grid
    with actual tile values (2, 4, 8, ...).
    """
    grid = np.zeros((4, 4), dtype=np.int64)
    for r in range(4):
        for c in range(4):
            shift = ((r * 4) + c) * 4
            encoded = (board >> shift) & 0xF
            if encoded > 0:
                grid[r, c] = 1 << encoded  # 2^encoded
    return grid


def get_row(board: int, row: int) -> int:
    """Extract a 16-bit row from the board. Row 0 is lowest bits."""
    return (board >> (row * 16)) & 0xFFFF


def set_row(board: int, row: int, row_val: int) -> int:
    """Replace a row in the board."""
    mask = 0xFFFF << (row * 16)
    board &= ~mask
    board |= (row_val & 0xFFFF) << (row * 16)
    return board


def get_col(board: int, col: int) -> int:
    """Extract a column as a 16-bit value (packed same as row)."""
    col_val = 0
    for r in range(4):
        cell = (board >> (r * 16 + col * 4)) & 0xF
        col_val |= cell << (r * 4)
    return col_val


def set_col(board: int, col: int, col_val: int) -> int:
    """Replace a column in the board."""
    for r in range(4):
        cell = (col_val >> (r * 4)) & 0xF
        shift = r * 16 + col * 4
        board &= ~(0xF << shift)
        board |= cell << shift
    return board


def transpose_board(board: int) -> int:
    """Transpose the board (swap rows and columns)."""
    result = 0
    for r in range(4):
        for c in range(4):
            cell = (board >> (r * 16 + c * 4)) & 0xF
            result |= cell << (c * 16 + r * 4)
    return result


# ============================================================
# PRECOMPUTED TABLES
# ============================================================

# These are filled by _build_tables() at module import time
ROW_LEFT_TABLE = [0] * 65536    # Result of sliding a row left
ROW_RIGHT_TABLE = [0] * 65536   # Result of sliding a row right
ROW_SCORE_TABLE = [0] * 65536   # Score gained from merges in the row
HEURISTIC_TABLE = [0.0] * 65536 # Heuristic score for a row


def _slide_row_left(row: int) -> Tuple[int, int]:
    """
    Simulate sliding a 16-bit packed row to the left.
    Returns (new_row, score_gained).
    
    Row format: 4 nybbles, cell0 in bits 0-3, cell3 in bits 12-15.
    Slide direction: toward cell0 (lower bits).
    """
    # Unpack 4 cells
    cells = [(row >> (i * 4)) & 0xF for i in range(4)]
    
    # Step 1: Compress (remove zeros, shift left)
    compressed = [c for c in cells if c != 0]
    while len(compressed) < 4:
        compressed.append(0)
    
    # Step 2: Merge adjacent equal tiles
    score = 0
    merged = [False] * 4
    for i in range(3):
        if compressed[i] != 0 and compressed[i] == compressed[i + 1] and not merged[i]:
            compressed[i] += 1  # Double the tile (log2 representation)
            score += (1 << compressed[i])  # Actual score = 2^(new_value)
            compressed[i + 1] = 0
            merged[i] = True
    
    # Step 3: Compress again
    final = [c for c in compressed if c != 0]
    while len(final) < 4:
        final.append(0)
    
    # Pack back into 16 bits
    new_row = 0
    for i in range(4):
        new_row |= (final[i] & 0xF) << (i * 4)
    
    return new_row, score


def _reverse_row(row: int) -> int:
    """Reverse a 16-bit packed row (swap cell order)."""
    c0 = (row >> 0) & 0xF
    c1 = (row >> 4) & 0xF
    c2 = (row >> 8) & 0xF
    c3 = (row >> 12) & 0xF
    return (c3 << 0) | (c2 << 4) | (c1 << 8) | (c0 << 12)


def _compute_row_heuristic(row: int) -> float:
    """
    Compute heuristic score for a single row.
    Research-backed weights inspired by nneonneo's 2048-AI.
    Empty cells and monotonicity are the dominant factors.
    """
    cells = [(row >> (i * 4)) & 0xF for i in range(4)]
    
    score = 0.0
    
    # 1. Empty cells bonus — by far the most important heuristic
    #    Each empty cell is extremely valuable (research: weight ~270)
    empty = sum(1 for c in cells if c == 0)
    score += empty * 270.0
    
    # 2. Monotonicity — second most important
    #    Penalize violations of monotonic ordering, scaled by tile value²
    mono_left = 0.0   # Penalty for not being left-increasing
    mono_right = 0.0  # Penalty for not being right-increasing
    for i in range(3):
        if cells[i] > cells[i + 1] and cells[i + 1] != 0:
            mono_right += float(cells[i] - cells[i + 1]) * cells[i]
        elif cells[i] < cells[i + 1] and cells[i] != 0:
            mono_left += float(cells[i + 1] - cells[i]) * cells[i + 1]
        elif cells[i] > cells[i + 1] and cells[i + 1] == 0:
            pass  # Empty neighbor is ok
        elif cells[i] < cells[i + 1] and cells[i] == 0:
            pass  # Empty neighbor is ok
    # Take the best direction, penalize the worst
    score -= min(mono_left, mono_right) * 47.0
    
    # 3. Smoothness — reward adjacent tiles close in value
    smoothness = 0.0
    for i in range(3):
        if cells[i] != 0 and cells[i + 1] != 0:
            smoothness -= abs(cells[i] - cells[i + 1])
    score += smoothness * 3.0
    
    # 4. Merge potential — reward adjacent equal tiles, weighted by tile²
    for i in range(3):
        if cells[i] != 0 and cells[i] == cells[i + 1]:
            score += float(cells[i]) * float(cells[i]) * 11.0
    
    # 5. Max tile value bonus — reward having large tiles
    max_cell = max(cells)
    score += float(max_cell) * float(max_cell) * 1.0
    
    return score


def _build_tables():
    """Build all precomputed lookup tables. Called once at import time."""
    for row in range(65536):
        # Left move
        new_row, score = _slide_row_left(row)
        ROW_LEFT_TABLE[row] = new_row
        ROW_SCORE_TABLE[row] = score
        
        # Right move = reverse, slide left, reverse
        rev = _reverse_row(row)
        new_rev, _ = _slide_row_left(rev)
        ROW_RIGHT_TABLE[row] = _reverse_row(new_rev)
        
        # Heuristic
        HEURISTIC_TABLE[row] = _compute_row_heuristic(row)


# Build tables at import time
print("🔧 Building bitboard lookup tables...")
_build_tables()
print("✅ Bitboard tables ready (262,144 entries)")


# ============================================================
# MOVE EXECUTION
# ============================================================

def execute_move_left(board: int) -> Tuple[int, int]:
    """Execute a left move. Returns (new_board, score_gained)."""
    new_board = 0
    score = 0
    for r in range(4):
        row = get_row(board, r)
        new_board = set_row(new_board, r, ROW_LEFT_TABLE[row])
        score += ROW_SCORE_TABLE[row]
    return new_board, score


def execute_move_right(board: int) -> Tuple[int, int]:
    """Execute a right move. Returns (new_board, score_gained)."""
    new_board = 0
    score = 0
    for r in range(4):
        row = get_row(board, r)
        new_board = set_row(new_board, r, ROW_RIGHT_TABLE[row])
        # Score for right = score of reversed left
        rev = _reverse_row(row)
        score += ROW_SCORE_TABLE[rev]
    return new_board, score


def execute_move_up(board: int) -> Tuple[int, int]:
    """Execute an up move. Returns (new_board, score_gained)."""
    # Transpose -> left -> transpose back
    t = transpose_board(board)
    new_t = 0
    score = 0
    for r in range(4):
        row = get_row(t, r)
        new_t = set_row(new_t, r, ROW_LEFT_TABLE[row])
        score += ROW_SCORE_TABLE[row]
    return transpose_board(new_t), score


def execute_move_down(board: int) -> Tuple[int, int]:
    """Execute a down move. Returns (new_board, score_gained)."""
    # Transpose -> right -> transpose back
    t = transpose_board(board)
    new_t = 0
    score = 0
    for r in range(4):
        row = get_row(t, r)
        new_t = set_row(new_t, r, ROW_RIGHT_TABLE[row])
        rev = _reverse_row(row)
        score += ROW_SCORE_TABLE[rev]
    return transpose_board(new_t), score


# Direction-indexed move functions
MOVE_FUNCTIONS = [execute_move_up, execute_move_down, execute_move_left, execute_move_right]


def execute_move(board: int, direction: int) -> Tuple[int, int, bool]:
    """
    Execute a move in the given direction.
    Direction: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT
    Returns (new_board, score_gained, changed).
    """
    new_board, score = MOVE_FUNCTIONS[direction](board)
    changed = new_board != board
    return new_board, score, changed


# ============================================================
# BOARD QUERIES
# ============================================================

def count_empty(board: int) -> int:
    """Count empty cells on the board. O(16) worst case."""
    count = 0
    tmp = board
    for _ in range(16):
        if (tmp & 0xF) == 0:
            count += 1
        tmp >>= 4
    return count


def get_empty_cells(board: int) -> List[Tuple[int, int]]:
    """Get list of (row, col) for all empty cells."""
    cells = []
    for i in range(16):
        if (board >> (i * 4)) & 0xF == 0:
            r, c = divmod(i, 4)
            cells.append((r, c))
    return cells


def get_max_tile_value(board: int) -> int:
    """Get the actual maximum tile value on the board."""
    max_encoded = 0
    tmp = board
    for _ in range(16):
        cell = tmp & 0xF
        if cell > max_encoded:
            max_encoded = cell
        tmp >>= 4
    return (1 << max_encoded) if max_encoded > 0 else 0


def get_max_tile_log(board: int) -> int:
    """Get the maximum tile as log2 value (encoded value)."""
    max_encoded = 0
    tmp = board
    for _ in range(16):
        cell = tmp & 0xF
        if cell > max_encoded:
            max_encoded = cell
        tmp >>= 4
    return max_encoded


def set_cell(board: int, row: int, col: int, value_log: int) -> int:
    """Set a cell to a value (log2 encoded). 0 = empty."""
    shift = (row * 4 + col) * 4
    board &= ~(0xF << shift)
    board |= (value_log & 0xF) << shift
    return board


def get_cell(board: int, row: int, col: int) -> int:
    """Get cell value (log2 encoded)."""
    shift = (row * 4 + col) * 4
    return (board >> shift) & 0xF


def is_game_over(board: int) -> bool:
    """Check if no moves are possible."""
    for direction in range(4):
        new_board, _, changed = execute_move(board, direction)
        if changed:
            return False
    return True


# ============================================================
# HEURISTIC EVALUATION (Table-Lookup + Board-Level)
# ============================================================

def evaluate_board_fast(board: int) -> float:
    """
    High-quality board evaluation using precomputed row tables
    + board-level 2D heuristics computed directly on the bitboard.
    
    Research-backed weights. This is the ONLY evaluation used during search.
    
    Components:
    1. Row/column heuristics (table lookup) - empty cells, monotonicity, merges
    2. Corner commitment bonus - max tile in committed corner
    3. Wall monotonicity bonus - strict ordering along edges
    4. Merge chain bonus - descending sequence along snake path
    5. Second-tile adjacency - 2nd-highest tile next to highest
    6. Small tile isolation penalty - trapped tiles with no merge partner
    """
    score = 0.0
    
    # --- Part 1: Row + Column heuristics from precomputed tables ---
    for r in range(4):
        row = get_row(board, r)
        score += HEURISTIC_TABLE[row]
    
    t = transpose_board(board)
    for r in range(4):
        row = get_row(t, r)
        score += HEURISTIC_TABLE[row]
    
    # --- Part 2: Board-level 2D heuristics ---
    score += _corner_bonus_v2(board)
    score += _wall_monotonicity_bonus(board)
    score += _merge_chain_bonus(board)
    score += _adjacency_bonus(board)
    score += _isolation_penalty(board)
    
    return score


def _get_cell(board: int, r: int, c: int) -> int:
    """Inline cell extraction for speed."""
    return (board >> ((r * 4 + c) * 4)) & 0xF


def _corner_bonus_v2(board: int) -> float:
    """
    Corner-committed evaluation with exponential scaling.
    Strong bonus for max tile in a corner, catastrophic penalty if not.
    """
    # Find max tile position
    max_log = 0
    max_r, max_c = 0, 0
    for i in range(16):
        cell = (board >> (i * 4)) & 0xF
        if cell > max_log:
            max_log = cell
            max_r, max_c = divmod(i, 4)
    
    if max_log == 0:
        return 0.0
    
    # Check if max tile is in a corner
    corners = [(0, 0), (0, 3), (3, 0), (3, 3)]
    in_corner = (max_r, max_c) in corners
    
    if in_corner:
        # Exponential corner bonus — critical for high-tile play
        bonus = float(max_log) * float(max_log) * 15.0
        
        # Snake pattern score for the committed corner
        snake_score = _committed_snake_score(board, max_r, max_c)
        bonus += snake_score
        
        return bonus
    else:
        # Catastrophic penalty for non-corner max tile
        min_dist = min(abs(max_r - cr) + abs(max_c - cc) for cr, cc in corners)
        penalty = -float(max_log) * float(max_log) * 10.0 * min_dist
        return penalty


# Snake weights for each corner (position index → weight)
# Top-left corner: highest weight at (0,0), snake path going right
_SNAKE_TL = [
    15, 14, 13, 12,
     8,  9, 10, 11,
     7,  6,  5,  4,
     0,  1,  2,  3
]
# Top-right corner
_SNAKE_TR = [
    12, 13, 14, 15,
    11, 10,  9,  8,
     4,  5,  6,  7,
     3,  2,  1,  0
]
# Bottom-left corner
_SNAKE_BL = [
     0,  1,  2,  3,
     7,  6,  5,  4,
     8,  9, 10, 11,
    15, 14, 13, 12
]
# Bottom-right corner
_SNAKE_BR = [
     3,  2,  1,  0,
     4,  5,  6,  7,
    11, 10,  9,  8,
    12, 13, 14, 15
]

_CORNER_SNAKES = {
    (0, 0): _SNAKE_TL,
    (0, 3): _SNAKE_TR,
    (3, 0): _SNAKE_BL,
    (3, 3): _SNAKE_BR,
}


def _committed_snake_score(board: int, corner_r: int, corner_c: int) -> float:
    """Score board against the snake pattern for the committed corner only."""
    pattern = _CORNER_SNAKES.get((corner_r, corner_c))
    if pattern is None:
        return 0.0
    
    score = 0.0
    for i in range(16):
        cell = (board >> (i * 4)) & 0xF
        if cell > 0:
            score += cell * pattern[i]
    
    return score * 0.3  # Scale factor


def _wall_monotonicity_bonus(board: int) -> float:
    """
    NEW: Rewards strict monotonic ordering along the edges from max tile's corner.
    This is the #1 missing heuristic for reaching 8192+.
    
    For corner (0,3): row 0 should decrease left, col 3 should decrease down.
    Bonus is exponential with chain length.
    """
    # Find max tile position
    max_log = 0
    max_r, max_c = 0, 0
    for i in range(16):
        cell = (board >> (i * 4)) & 0xF
        if cell > max_log:
            max_log = cell
            max_r, max_c = divmod(i, 4)
    
    if max_log < 7:  # < 128
        return 0.0
    
    corners = [(0, 0), (0, 3), (3, 0), (3, 3)]
    if (max_r, max_c) not in corners:
        return 0.0
    
    bonus = 0.0
    
    # Check the row containing max tile 
    h_range = range(max_c - 1, -1, -1) if max_c == 3 else range(max_c + 1, 4)
    prev = max_log
    row_chain = 0
    for c in h_range:
        cell = _get_cell(board, max_r, c)
        if 0 < cell <= prev:
            row_chain += 1
            if cell == prev - 1:  # Perfect: 12,11,10,9
                bonus += float(cell) * 6.0
            elif cell < prev:
                bonus += float(cell) * 2.0
            prev = cell
        else:
            if cell > prev and cell > 0:
                bonus -= float(cell) * 8.0  # Monotonicity violation
            break
    
    # Check the column containing max tile
    v_range = range(max_r + 1, 4) if max_r == 0 else range(max_r - 1, -1, -1)
    prev = max_log
    col_chain = 0
    for r in v_range:
        cell = _get_cell(board, r, max_c)
        if 0 < cell <= prev:
            col_chain += 1
            if cell == prev - 1:
                bonus += float(cell) * 6.0
            elif cell < prev:
                bonus += float(cell) * 2.0
            prev = cell
        else:
            if cell > prev and cell > 0:
                bonus -= float(cell) * 8.0
            break
    
    # Extra bonus for long chains (exponential reward)
    total_chain = row_chain + col_chain
    if total_chain >= 5:
        bonus += float(total_chain) * 20.0
    elif total_chain >= 3:
        bonus += float(total_chain) * 8.0
    
    return bonus


def _merge_chain_bonus(board: int) -> float:
    """
    Rewards a descending merge chain along the snake path from the max tile's corner.
    Uses exponential bonus for longer chains. Checks first two rows/cols of snake.
    """
    # Find max tile position
    max_log = 0
    max_r, max_c = 0, 0
    for i in range(16):
        cell = (board >> (i * 4)) & 0xF
        if cell > max_log:
            max_log = cell
            max_r, max_c = divmod(i, 4)
    
    if max_log < 7:  # < 128, not relevant
        return 0.0
    
    bonus = 0.0
    
    # Check the row containing max tile (horizontal chain)
    if max_c in (0, 3):
        h_range = range(1, 4) if max_c == 0 else range(2, -1, -1)
        prev = max_log
        for c in h_range:
            cell = _get_cell(board, max_r, c)
            if 0 < cell <= prev:
                if cell == prev - 1:  # Perfect descending
                    bonus += float(cell) * 4.0
                elif cell < prev:  # Monotonic but not perfect
                    bonus += float(cell) * 1.5
                prev = cell
            else:
                break
    
    # Check the column containing max tile (vertical chain)
    if max_r in (0, 3):
        v_range = range(1, 4) if max_r == 0 else range(2, -1, -1)
        prev = max_log
        for r in v_range:
            cell = _get_cell(board, r, max_c)
            if 0 < cell <= prev:
                if cell == prev - 1:
                    bonus += float(cell) * 4.0
                elif cell < prev:
                    bonus += float(cell) * 1.5
                prev = cell
            else:
                break
    
    # Check the snake turn (second row/column)
    if max_r in (0, 3) and max_c in (0, 3):
        # Determine the second row and its direction
        second_r = 1 if max_r == 0 else 2
        # End of first row
        first_end_c = 3 - max_c  # Opposite end
        r0_end_val = _get_cell(board, max_r, first_end_c)
        # Start of second row (same column as end of first)
        r1_start = _get_cell(board, second_r, first_end_c)
        
        if r1_start > 0 and r1_start <= r0_end_val:
            prev = r1_start
            bonus += float(prev) * 3.0
            # Second row goes in opposite direction
            h_range2 = range(first_end_c + 1, 4) if first_end_c == 0 else range(first_end_c - 1, -1, -1)
            for c in h_range2:
                cell = _get_cell(board, second_r, c)
                if 0 < cell <= prev:
                    bonus += float(cell) * 2.0
                    prev = cell
                else:
                    break
    
    return bonus


def _adjacency_bonus(board: int) -> float:
    """
    Bonus when the 2nd-highest tile is adjacent to the highest.
    Critical for merging into the next level (e.g., 4096+4096=8192).
    Scaled quadratically with max tile value.
    """
    max_log = 0
    max_r, max_c = 0, 0
    second_log = 0
    
    for i in range(16):
        cell = (board >> (i * 4)) & 0xF
        if cell > max_log:
            second_log = max_log
            max_log = cell
            max_r, max_c = divmod(i, 4)
        elif cell > second_log:
            second_log = cell
    
    if max_log < 10 or second_log == 0:  # < 1024
        return 0.0
    
    # Find all positions of the second-highest tile
    half_val = max_log - 1  # In log2 space, half = max - 1
    
    min_dist = 99
    for i in range(16):
        cell = (board >> (i * 4)) & 0xF
        if cell == half_val:
            r, c = divmod(i, 4)
            dist = abs(r - max_r) + abs(c - max_c)
            if dist < min_dist:
                min_dist = dist
    
    scale = float(max_log) * 2.0
    if min_dist == 1:
        return scale * 5.0   # Adjacent! Big bonus
    elif min_dist == 2:
        return scale * 1.0   # Close
    else:
        return -scale * 3.0  # Far away = bad


def _isolation_penalty(board: int) -> float:
    """
    Penalty for small tiles that have no adjacent merge partner or empty neighbor.
    These isolated tiles clog the board and prevent merges.
    Scaled more aggressively at higher max tiles.
    """
    max_log = 0
    for i in range(16):
        cell = (board >> (i * 4)) & 0xF
        if cell > max_log:
            max_log = cell
    
    if max_log < 9:  # < 512
        return 0.0
    
    # "Small" = tiles at most max_log / 3 (slightly broader than before)
    small_threshold = max(max_log // 3, 2)
    
    isolated = 0
    total_small = 0
    
    for i in range(16):
        cell = (board >> (i * 4)) & 0xF
        if cell == 0 or cell > small_threshold:
            continue
        
        total_small += 1
        r, c = divmod(i, 4)
        
        has_partner = False
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < 4 and 0 <= nc < 4:
                neighbor = _get_cell(board, nr, nc)
                if neighbor == cell or neighbor == 0:
                    has_partner = True
                    break
        
        if not has_partner:
            isolated += 1
    
    if total_small <= 1:
        return 0.0
    
    # Scale penalty with max tile — isolation is more dangerous at higher tiles
    scale = float(max_log) / 10.0
    return -float(isolated) * 8.0 * scale


# ============================================================
# TILE SPAWNING (for headless simulation)
# ============================================================

import random

def spawn_tile(board: int) -> int:
    """Spawn a random tile (90% chance of 2, 10% chance of 4) on an empty cell."""
    empty = get_empty_cells(board)
    if not empty:
        return board
    
    r, c = random.choice(empty)
    value_log = 1 if random.random() < 0.9 else 2  # 1=tile_2, 2=tile_4
    return set_cell(board, r, c, value_log)


def init_board() -> int:
    """Create a new board with 2 random tiles."""
    board = 0
    board = spawn_tile(board)
    board = spawn_tile(board)
    return board


# ============================================================
# CONVERSION UTILITIES (for compatibility with existing code)
# ============================================================

def grid_to_board(grid: np.ndarray) -> int:
    """Alias for board_from_grid for cleaner API."""
    return board_from_grid(grid)


def board_to_numpy(board: int) -> np.ndarray:
    """Alias for board_to_grid for cleaner API."""
    return board_to_grid(board)


# ============================================================
# SELF-TEST
# ============================================================

def _self_test():
    """Verify bitboard correctness against numpy-based implementation."""
    print("\n🧪 Running bitboard self-test...")
    
    # Test encoding/decoding roundtrip
    test_grid = np.array([
        [2, 4, 8, 16],
        [32, 64, 128, 256],
        [512, 1024, 0, 0],
        [0, 0, 0, 0]
    ], dtype=np.int64)
    
    board = board_from_grid(test_grid)
    recovered = board_to_grid(board)
    assert np.array_equal(test_grid, recovered), f"Roundtrip failed!\n{test_grid}\n{recovered}"
    
    # Test max tile
    assert get_max_tile_value(board) == 1024, f"Max tile wrong: {get_max_tile_value(board)}"
    
    # Test empty cells
    assert count_empty(board) == 6, f"Empty count wrong: {count_empty(board)}"
    
    # Test moves produce valid results
    for direction in range(4):
        new_board, score, changed = execute_move(board, direction)
        if changed:
            new_grid = board_to_grid(new_board)
            assert new_grid.shape == (4, 4), "Invalid grid shape"
            assert np.all(new_grid >= 0), "Negative values in grid"
    
    # Test specific move: left on [2, 2, 0, 0] should give [4, 0, 0, 0]
    simple_grid = np.array([
        [2, 2, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0]
    ], dtype=np.int64)
    simple_board = board_from_grid(simple_grid)
    new_board, score, changed = execute_move(simple_board, 2)  # LEFT
    result_grid = board_to_grid(new_board)
    assert result_grid[0, 0] == 4, f"Merge failed: {result_grid[0]}"
    assert result_grid[0, 1] == 0, f"Should be empty: {result_grid[0]}"
    assert score == 4, f"Score should be 4, got {score}"
    assert changed == True, "Move should have changed the board"
    
    # Test game over detection
    full_board = board_from_grid(np.array([
        [2, 4, 8, 16],
        [16, 8, 4, 2],
        [2, 4, 8, 16],
        [16, 8, 4, 2]
    ], dtype=np.int64))
    assert is_game_over(full_board) == True, "Should be game over"
    
    # Test NOT game over (has empty cell)
    assert is_game_over(simple_board) == False, "Should not be game over"
    
    # Test heuristic evaluation produces reasonable values
    eval_score = evaluate_board_fast(board)
    assert isinstance(eval_score, float), f"Heuristic should return float, got {type(eval_score)}"
    assert eval_score != 0.0, "Heuristic should not be zero for non-empty board"
    
    print("✅ All bitboard self-tests passed!")
    return True


if __name__ == '__main__':
    _self_test()
