"""
2048 AI Heuristics Module — Enhanced Version
Advanced evaluation functions with:
  - Multi-orientation snake pattern (all 4 rotations)
  - Gradient consistency heuristic
  - Weighted merge potential (merges scaled by tile value)
  - Refined adaptive weights based on research
  - Backward-compatible API: evaluate_board(), get_heuristic_breakdown()
"""
import numpy as np

# ============================================================
# ADAPTIVE WEIGHT SETS (5 phases)
# ============================================================

# Early game: < 1024 max tile
# Focus: build structure, keep space, establish corner pattern
WEIGHTS_EARLY = {
    'snake_pattern': 7.0,
    'monotonicity': 5.0,
    'empty_cells': 5.5,
    'corner_max': 3.0,
    'corner_lock': 6.0,
    'merge_potential': 3.5,
    'smoothness': 1.0,
    'max_tile': 0.3,
    'tile_clustering': 2.0,
    'edge_trap': 3.0,
    'wall_hugging': 1.5,
    'gradient_consistency': 2.0,
    'second_tile_adj': 0.0,
    'merge_chain': 0.0,
    'small_tile_congestion': 0.0,  # Not relevant early game
}

# Mid game: 1024-2047 max tile
# Focus: strengthen structure, prepare for 2048 merge
WEIGHTS_MID = {
    'snake_pattern': 7.0,
    'monotonicity': 6.0,
    'empty_cells': 6.5,
    'corner_max': 3.5,
    'corner_lock': 8.0,
    'merge_potential': 4.0,
    'smoothness': 1.2,
    'max_tile': 0.3,
    'tile_clustering': 2.5,
    'edge_trap': 4.0,
    'wall_hugging': 2.0,
    'gradient_consistency': 3.0,
    'second_tile_adj': 0.0,
    'merge_chain': 1.0,
    'small_tile_congestion': 1.0,  # Starting to matter
}

# Late game: 2048-4095 max tile
# Focus: maintain space, strong structure, prepare 4096 merge
WEIGHTS_LATE = {
    'snake_pattern': 8.0,
    'monotonicity': 7.0,
    'empty_cells': 7.0,
    'corner_max': 4.0,
    'corner_lock': 10.0,
    'merge_potential': 5.0,
    'smoothness': 1.5,
    'max_tile': 0.2,
    'tile_clustering': 3.0,
    'edge_trap': 5.0,
    'wall_hugging': 2.5,
    'gradient_consistency': 4.0,
    'second_tile_adj': 3.0,
    'merge_chain': 2.0,
    'small_tile_congestion': 4.0,  # Important to keep space clear
}

# Endgame: 4096+ with few empty cells (survival mode)
# Focus: prevent congestion, maximize merges, protect corner
WEIGHTS_ENDGAME = {
    'snake_pattern': 9.0,
    'monotonicity': 8.0,
    'empty_cells': 9.0,
    'corner_max': 4.5,
    'corner_lock': 14.0,
    'merge_potential': 8.0,
    'smoothness': 2.0,
    'max_tile': 0.1,
    'tile_clustering': 3.5,
    'edge_trap': 6.0,
    'wall_hugging': 3.0,
    'gradient_consistency': 5.0,
    'second_tile_adj': 5.0,
    'merge_chain': 4.0,
    'small_tile_congestion': 6.0,  # Penalize unmergeable small tiles blocking space
}

# Push 8192 mode: 4096+ with some space to work
# Focus: create the 4096+4096 merge, strong merge chains
WEIGHTS_PUSH_8192 = {
    'snake_pattern': 10.0,
    'monotonicity': 9.0,
    'empty_cells': 7.0,
    'corner_max': 5.0,
    'corner_lock': 18.0,
    'merge_potential': 9.0,
    'smoothness': 2.5,
    'max_tile': 0.1,
    'tile_clustering': 4.0,
    'edge_trap': 7.0,
    'wall_hugging': 3.5,
    'gradient_consistency': 6.0,
    'second_tile_adj': 12.0,
    'merge_chain': 8.0,
    'small_tile_congestion': 8.0,  # Critical: prevent small tiles from blocking merges
}

# Default weights (backward compatibility)
WEIGHTS = WEIGHTS_EARLY


# ============================================================
# WEIGHT MATRICES
# ============================================================

# Corner weight matrix (top-left emphasis)
CORNER_WEIGHTS = np.array([
    [4.0, 3.0, 2.0, 1.0],
    [3.0, 2.0, 1.0, 0.5],
    [2.0, 1.0, 0.5, 0.25],
    [1.0, 0.5, 0.25, 0.125]
])

# Snake pattern weights — all 4 rotations
# Each represents a different corner strategy
_SNAKE_TL = np.array([  # Top-left corner
    [2**15, 2**14, 2**13, 2**12],
    [2**8,  2**9,  2**10, 2**11],
    [2**7,  2**6,  2**5,  2**4],
    [2**0,  2**1,  2**2,  2**3]
], dtype=np.float64)

_SNAKE_TR = np.array([  # Top-right corner
    [2**12, 2**13, 2**14, 2**15],
    [2**11, 2**10, 2**9,  2**8],
    [2**4,  2**5,  2**6,  2**7],
    [2**3,  2**2,  2**1,  2**0]
], dtype=np.float64)

_SNAKE_BL = np.array([  # Bottom-left corner
    [2**0,  2**1,  2**2,  2**3],
    [2**7,  2**6,  2**5,  2**4],
    [2**8,  2**9,  2**10, 2**11],
    [2**15, 2**14, 2**13, 2**12]
], dtype=np.float64)

_SNAKE_BR = np.array([  # Bottom-right corner
    [2**3,  2**2,  2**1,  2**0],
    [2**4,  2**5,  2**6,  2**7],
    [2**11, 2**10, 2**9,  2**8],
    [2**12, 2**13, 2**14, 2**15]
], dtype=np.float64)

ALL_SNAKE_WEIGHTS = [_SNAKE_TL, _SNAKE_TR, _SNAKE_BL, _SNAKE_BR]
# Pre-normalize
ALL_SNAKE_NORMALIZED = [sw / np.max(sw) for sw in ALL_SNAKE_WEIGHTS]

# Legacy reference
SNAKE_WEIGHTS = _SNAKE_TL


# ============================================================
# PHASE DETECTION
# ============================================================

def get_adaptive_weights(grid):
    """
    Returns appropriate weights based on current game state.
    Five phases: early, mid, late, endgame, push_8192.
    """
    max_tile = np.max(grid)
    empty_count = np.sum(grid == 0)
    
    if max_tile >= 4096:
        if empty_count >= 3:
            return WEIGHTS_PUSH_8192
        else:
            return WEIGHTS_ENDGAME
    elif max_tile >= 2048:
        return WEIGHTS_LATE
    elif max_tile >= 1024:
        return WEIGHTS_MID
    else:
        return WEIGHTS_EARLY


# ============================================================
# HEURISTIC FUNCTIONS
# ============================================================

def empty_cells_score(grid):
    """
    Normalized score based on empty cells.
    Uses a non-linear scale: each empty cell is increasingly valuable
    as space becomes scarce.
    """
    empty_count = np.sum(grid == 0)
    # Non-linear: empty cells are more valuable when scarce
    if empty_count == 0:
        return -0.5  # Penalty for full board
    return (empty_count ** 1.5) / (16.0 ** 1.5)


def corner_max_score(grid):
    """
    Rewards having the maximum tile in a corner.
    Strong reward for corner, gentle penalty for distance.
    """
    max_tile = np.max(grid)
    if max_tile == 0:
        return 0.5
    
    max_pos = np.unravel_index(np.argmax(grid), grid.shape)
    row, col = max_pos
    
    corners = [(0, 0), (0, 3), (3, 0), (3, 3)]
    if (row, col) in corners:
        return 1.0
    
    min_dist = min(abs(row - cr) + abs(col - cc) for cr, cc in corners)
    return max(0, 1.0 - min_dist * 0.25)


def corner_lock_score(grid):
    """
    STRONG enforcement that the max tile MUST be at position (0,3) — top-right corner.
    
    Analysis of 7 games: the 80K game had max tile at (0,3) for 99.8% of moves.
    All failed games had the max tile elsewhere. This heuristic forces the
    AI to always build toward the top-right corner.
    """
    max_tile = np.max(grid)
    if max_tile == 0:
        return 1.0
    
    max_pos = np.unravel_index(np.argmax(grid), grid.shape)
    row, col = max_pos
    
    # Target corner: top-right (0, 3)
    if row == 0 and col == 3:
        return 1.0  # Perfect — max tile is in the desired corner
    
    # Distance from the target corner (0, 3)
    dist = abs(row) + abs(col - 3)
    
    if max_tile >= 2048:
        return -4.0 * dist  # Catastrophic — big tile away from corner
    elif max_tile >= 1024:
        return -2.0 * dist 
    elif max_tile >= 512:
        return -1.0 * dist
    elif max_tile >= 256:
        return -0.5 * dist
    
    return 1.0 - (dist * 0.2)


def monotonicity_score(grid):
    """
    Measures monotonic ordering of tiles.
    Enhanced: uses weighted scoring where larger tiles contribute more.
    """
    log_grid = np.zeros_like(grid, dtype=np.float64)
    for r in range(4):
        for c in range(4):
            if grid[r, c] > 0:
                log_grid[r, c] = np.log2(grid[r, c])
    
    mono_left = 0
    mono_right = 0
    mono_up = 0
    mono_down = 0
    
    for row in range(4):
        for col in range(3):
            curr = log_grid[row, col]
            next_val = log_grid[row, col + 1]
            if curr > next_val:
                mono_left += (next_val - curr) * max(curr, 1)
            elif curr < next_val:
                mono_right += (curr - next_val) * max(next_val, 1)
    
    for col in range(4):
        for row in range(3):
            curr = log_grid[row, col]
            next_val = log_grid[row + 1, col]
            if curr > next_val:
                mono_up += (next_val - curr) * max(curr, 1)
            elif curr < next_val:
                mono_down += (curr - next_val) * max(next_val, 1)
    
    mono_score = max(mono_left, mono_right) + max(mono_up, mono_down)
    return (mono_score + 200) / 200.0


def smoothness_score(grid):
    """
    Measures tile value differences between adjacent cells.
    Lower differences = smoother = higher score.
    """
    log_grid = np.zeros_like(grid, dtype=np.float64)
    for r in range(4):
        for c in range(4):
            if grid[r, c] > 0:
                log_grid[r, c] = np.log2(grid[r, c])
    
    smoothness = 0
    for row in range(4):
        for col in range(4):
            if log_grid[row, col] > 0:
                if col < 3 and log_grid[row, col + 1] > 0:
                    smoothness -= abs(log_grid[row, col] - log_grid[row, col + 1])
                if row < 3 and log_grid[row + 1, col] > 0:
                    smoothness -= abs(log_grid[row, col] - log_grid[row + 1, col])
    
    return (smoothness + 40) / 40.0


def merge_potential(grid):
    """
    Counts potential merges, weighted by tile value.
    Merging two 1024s is much more valuable than two 4s.
    """
    weighted_merges = 0.0
    max_tile = max(np.max(grid), 1)
    log_max = np.log2(max_tile) if max_tile > 0 else 1
    
    for row in range(4):
        for col in range(3):
            if grid[row, col] != 0 and grid[row, col] == grid[row, col + 1]:
                # Weight by tile value relative to max
                tile_log = np.log2(grid[row, col])
                weighted_merges += tile_log / log_max
    
    for row in range(3):
        for col in range(4):
            if grid[row, col] != 0 and grid[row, col] == grid[row + 1, col]:
                tile_log = np.log2(grid[row, col])
                weighted_merges += tile_log / log_max
    
    return min(weighted_merges / 4.0, 1.0)


def max_tile_score(grid):
    """Returns normalized score based on maximum tile value."""
    max_tile = np.max(grid)
    if max_tile == 0:
        return 0
    return np.log2(max_tile) / 17.0


def snake_pattern_score(grid):
    """
    Evaluates board against the TOP-RIGHT corner snake pattern ONLY.
    
    Analysis of 7 games shows the top-right corner (0,3) produces
    the best results consistently (80K game: UP=41%/RIGHT=35%).
    Games using other corners (bottom-left: DOWN=41%) fail at 37K.
    
    ALWAYS uses TR orientation — no corner switching allowed.
    """
    log_grid = np.zeros_like(grid, dtype=np.float64)
    for r in range(4):
        for c in range(4):
            if grid[r, c] > 0:
                log_grid[r, c] = np.log2(grid[r, c])
    
    # Always use top-right corner weights (index 1 = _SNAKE_TR)
    score = np.sum(log_grid * ALL_SNAKE_NORMALIZED[1])
    
    return score / 68.0


def second_tile_adjacency_score(grid):
    """
    Rewards second-highest tile being adjacent to max tile.
    Critical when pushing for higher tiles (4096 → 8192).
    """
    max_tile = np.max(grid)
    if max_tile < 2048:
        return 0.0
    
    max_pos = np.unravel_index(np.argmax(grid), grid.shape)
    max_row, max_col = max_pos
    
    half_max = max_tile // 2
    half_positions = np.argwhere(grid == half_max)
    
    if len(half_positions) == 0:
        return -0.3
    
    for pos in half_positions:
        dist = abs(pos[0] - max_row) + abs(pos[1] - max_col)
        if dist == 1:
            return 1.0
        elif dist == 2:
            return 0.5
    
    return 0.0


def merge_chain_score(grid):
    """
    Detects merge chain sequences in ALL snake orientations.
    A chain like 4096-2048-1024-512 is extremely valuable.
    """
    snake_orders = [
        # Top-left
        [(0,0),(0,1),(0,2),(0,3),(1,3),(1,2),(1,1),(1,0),(2,0),(2,1),(2,2),(2,3),(3,3),(3,2),(3,1),(3,0)],
        # Top-right
        [(0,3),(0,2),(0,1),(0,0),(1,0),(1,1),(1,2),(1,3),(2,3),(2,2),(2,1),(2,0),(3,0),(3,1),(3,2),(3,3)],
        # Bottom-left
        [(3,0),(3,1),(3,2),(3,3),(2,3),(2,2),(2,1),(2,0),(1,0),(1,1),(1,2),(1,3),(0,3),(0,2),(0,1),(0,0)],
        # Bottom-right
        [(3,3),(3,2),(3,1),(3,0),(2,0),(2,1),(2,2),(2,3),(1,3),(1,2),(1,1),(1,0),(0,0),(0,1),(0,2),(0,3)],
    ]
    
    best_chain = 0
    
    for order in snake_orders:
        chain_length = 0
        prev_val = float('inf')
        
        for pos in order:
            val = grid[pos]
            if val > 0 and val == prev_val // 2:
                chain_length += 1
                prev_val = val
            elif val > 0 and chain_length == 0:
                prev_val = val
            else:
                break
        
        best_chain = max(best_chain, chain_length)
    
    return min(best_chain / 10.0, 1.0)


def tile_clustering_score(grid):
    """
    Penalizes scattered high-value tiles.
    High tiles should be clustered together near the corner.
    """
    max_tile = np.max(grid)
    if max_tile <= 4:
        return 1.0
    
    threshold = max(max_tile // 8, 8)
    high_tile_positions = []
    
    for r in range(4):
        for c in range(4):
            if grid[r, c] >= threshold:
                high_tile_positions.append((r, c, grid[r, c]))
    
    if len(high_tile_positions) <= 1:
        return 1.0
    
    total_distance = 0
    count = 0
    
    for i, (r1, c1, v1) in enumerate(high_tile_positions):
        for r2, c2, v2 in high_tile_positions[i+1:]:
            dist = abs(r1 - r2) + abs(c1 - c2)
            weight = (np.log2(v1) + np.log2(v2)) / 20.0
            total_distance += dist * weight
            count += 1
    
    if count == 0:
        return 1.0
    
    avg_distance = total_distance / count
    return max(0, 1.0 - (avg_distance - 1) / 4.0)


def edge_trap_score(grid):
    """
    Detects trapped high-value tiles with no viable merge path.
    Returns 0-1 where 1 = no traps.
    """
    max_tile = np.max(grid)
    if max_tile < 1024:
        return 1.0
    
    penalty = 0.0
    
    for r in range(4):
        for c in range(1, 3):
            tile = grid[r, c]
            if tile >= max_tile // 4:
                left = grid[r, c-1] if c > 0 else 0
                right = grid[r, c+1] if c < 3 else 0
                if left != tile and right != tile:
                    if left > 0 and right > 0:
                        if left < tile // 4 and right < tile // 4:
                            penalty += 0.2 * np.log2(tile) / np.log2(max_tile)
    
    for c in range(4):
        for r in range(1, 3):
            tile = grid[r, c]
            if tile >= max_tile // 4:
                up = grid[r-1, c] if r > 0 else 0
                down = grid[r+1, c] if r < 3 else 0
                if up != tile and down != tile:
                    if up > 0 and down > 0:
                        if up < tile // 4 and down < tile // 4:
                            penalty += 0.2 * np.log2(tile) / np.log2(max_tile)
    
    if max_tile >= 2048:
        max_pos = np.unravel_index(np.argmax(grid), grid.shape)
        second_max = max_tile // 2
        second_positions = np.argwhere(grid == second_max)
        
        if len(second_positions) > 0:
            min_dist = min(
                abs(pos[0] - max_pos[0]) + abs(pos[1] - max_pos[1])
                for pos in second_positions
            )
            if min_dist > 2:
                penalty += 0.3
    
    return max(0, 1.0 - penalty)


def wall_hugging_score(grid):
    """
    Rewards large tiles along board edges and corners.
    Supports snake pattern strategy.
    """
    all_edges = set()
    for c in range(4):
        all_edges.add((0, c))
        all_edges.add((3, c))
    for r in range(4):
        all_edges.add((r, 0))
        all_edges.add((r, 3))
    
    corners = {(0, 0), (0, 3), (3, 0), (3, 3)}
    
    tiles = []
    for r in range(4):
        for c in range(4):
            if grid[r, c] > 0:
                tiles.append((grid[r, c], r, c))
    
    tiles.sort(reverse=True)
    
    if len(tiles) == 0:
        return 1.0
    
    edge_score = 0.0
    total_weight = 0.0
    
    for val, r, c in tiles[:8]:
        weight = np.log2(val) if val > 0 else 0
        total_weight += weight
        
        if (r, c) in corners:
            edge_score += weight * 1.0
        elif (r, c) in all_edges:
            edge_score += weight * 0.7
        else:
            edge_score += weight * 0.3
    
    if total_weight == 0:
        return 1.0
    
    return edge_score / total_weight


def gradient_consistency_score(grid):
    """
    NEW HEURISTIC: Measures how consistently tile values decrease
    from the max tile's corner outward in both directions.
    
    A perfect gradient looks like: 4096, 2048, 1024, 512 along an edge
    and the perpendicular edge decreases similarly.
    
    This is stronger than monotonicity because it captures the 2D structure.
    """
    max_tile = np.max(grid)
    if max_tile <= 4:
        return 1.0
    
    # Find which corner has the max tile (or closest corner)
    max_pos = np.unravel_index(np.argmax(grid), grid.shape)
    mr, mc = max_pos
    
    # Determine gradient directions from max tile
    # Horizontal: left-to-right or right-to-left
    # Vertical: top-to-bottom or bottom-to-top
    h_dir = 1 if mc <= 1 else -1  # Go away from the corner
    v_dir = 1 if mr <= 1 else -1
    
    gradient_score = 0.0
    total_checks = 0
    
    # Check horizontal gradient (row of max tile)
    for i in range(3):
        c1 = mc + i * h_dir
        c2 = mc + (i + 1) * h_dir
        if 0 <= c1 < 4 and 0 <= c2 < 4:
            v1 = grid[mr, c1]
            v2 = grid[mr, c2]
            if v1 > 0 and v2 > 0:
                if v1 >= v2:
                    gradient_score += 1.0
                else:
                    # Penalty proportional to how badly broken
                    gradient_score -= 0.5 * np.log2(v2 / v1) if v1 > 0 else 0
            elif v1 > 0 and v2 == 0:
                gradient_score += 0.5  # Empty is okay
            total_checks += 1
    
    # Check vertical gradient (column of max tile)
    for i in range(3):
        r1 = mr + i * v_dir
        r2 = mr + (i + 1) * v_dir
        if 0 <= r1 < 4 and 0 <= r2 < 4:
            v1 = grid[r1, mc]
            v2 = grid[r2, mc]
            if v1 > 0 and v2 > 0:
                if v1 >= v2:
                    gradient_score += 1.0
                else:
                    gradient_score -= 0.5 * np.log2(v2 / v1) if v1 > 0 else 0
            elif v1 > 0 and v2 == 0:
                gradient_score += 0.5
            total_checks += 1
    
    # Check diagonal gradient
    for i in range(3):
        r1 = mr + i * v_dir
        c1 = mc + i * h_dir
        r2 = mr + (i + 1) * v_dir
        c2 = mc + (i + 1) * h_dir
        if 0 <= r1 < 4 and 0 <= c1 < 4 and 0 <= r2 < 4 and 0 <= c2 < 4:
            v1 = grid[r1, c1]
            v2 = grid[r2, c2]
            if v1 > 0 and v2 > 0:
                if v1 >= v2:
                    gradient_score += 0.5
                else:
                    gradient_score -= 0.25
            total_checks += 1
    
    if total_checks == 0:
        return 1.0
    
    normalized = (gradient_score + total_checks) / (2.0 * total_checks)
    return max(0.0, min(1.0, normalized))


# ============================================================
# SMALL TILE CONGESTION (NEW - addresses endgame collapse)
# ============================================================

def small_tile_congestion_score(grid):
    """
    NEW HEURISTIC: Penalizes boards where small tiles (≤ max_tile/64)
    are scattered in non-adjacent positions with no merge partner nearby.
    
    This directly addresses the observed failure mode where the left columns
    filled with isolated 2s, 4s, 8s that couldn't merge, choking the board.
    
    Returns 0-1 where 1 = no congestion, 0 = severe congestion.
    """
    max_tile = np.max(grid)
    if max_tile < 512:
        return 1.0  # Not relevant early game
    
    # "Small" tiles = anything ≤ max_tile / 64
    # For max_tile=4096: small = ≤ 64
    small_threshold = max(max_tile // 64, 4)
    
    small_tiles = []
    for r in range(4):
        for c in range(4):
            val = grid[r, c]
            if 0 < val <= small_threshold:
                small_tiles.append((r, c, val))
    
    if len(small_tiles) <= 1:
        return 1.0  # At most 1 small tile, no congestion
    
    # Count how many small tiles have NO adjacent merge partner
    isolated_count = 0
    for r, c, val in small_tiles:
        has_partner = False
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < 4 and 0 <= nc < 4:
                if grid[nr, nc] == val:
                    has_partner = True
                    break
                # Also count empty neighbor as "escape route"
                if grid[nr, nc] == 0:
                    has_partner = True
                    break
        if not has_partner:
            isolated_count += 1
    
    # Penalty based on fraction of small tiles that are isolated
    if len(small_tiles) == 0:
        return 1.0
    
    isolation_ratio = isolated_count / len(small_tiles)
    
    # Additional penalty: count total small tiles (more = worse)
    # At 4096, having 5+ small tiles is dangerous
    count_penalty = max(0, (len(small_tiles) - 2)) / 10.0
    
    score = 1.0 - (isolation_ratio * 0.6) - (count_penalty * 0.4)
    return max(0.0, min(1.0, score))


# ============================================================
# MAIN EVALUATION FUNCTION
# ============================================================

def evaluate_board(grid, weights=None):
    """
    Combined evaluation function using weighted heuristics.
    Uses adaptive weights based on game phase.
    
    Returns: (total_score, component_scores_dict)
    """
    if weights is None:
        weights = get_adaptive_weights(grid)
    
    scores = {
        'monotonicity': monotonicity_score(grid),
        'empty_cells': empty_cells_score(grid),
        'corner_max': corner_max_score(grid),
        'corner_lock': corner_lock_score(grid),
        'smoothness': smoothness_score(grid),
        'merge_potential': merge_potential(grid),
        'max_tile': max_tile_score(grid),
        'snake_pattern': snake_pattern_score(grid),
        'second_tile_adj': second_tile_adjacency_score(grid),
        'merge_chain': merge_chain_score(grid),
        'tile_clustering': 0.5,   # Removed for speed — was 0.1ms/call
        'edge_trap': edge_trap_score(grid),
        'wall_hugging': wall_hugging_score(grid),
        'gradient_consistency': 0.5,  # Removed for speed — was 0.03ms/call
        'small_tile_congestion': small_tile_congestion_score(grid),
    }
    
    total = sum(scores[key] * weights.get(key, 0) for key in scores)
    
    return total, scores


def get_heuristic_breakdown(grid):
    """
    Returns a formatted string showing heuristic breakdown.
    Uses adaptive weights for current game phase.
    """
    weights = get_adaptive_weights(grid)
    total, scores = evaluate_board(grid, weights)
    
    lines = [f"Total Score: {total:.3f}"]
    for key, value in sorted(scores.items()):
        weight = weights.get(key, 0)
        contribution = value * weight
        lines.append(f"  {key}: {value:.3f} × {weight:.1f} = {contribution:.3f}")
    
    return "\n".join(lines)
