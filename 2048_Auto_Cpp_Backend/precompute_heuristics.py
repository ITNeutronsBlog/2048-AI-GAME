"""
2048 AI — Heuristic Table Generator for C++ Engine
Generates precomputed lookup tables with nneonneo-inspired weights.

Key differences from old version:
 1. Uses nneonneo's research-backed weight constants (CMA-ES tuned)
 2. Monotonicity penalizes violations scaled by tile_value² (not linear)
 3. Merge potential weighted by tile_value² (big merges >> small merges)
 4. Smoothness heuristic added (penalize adjacent tile differences)
 5. Max tile quadratic bonus
 6. Proper empty cell exponential scaling (weight=270, most critical)
 7. Separate row/col tables with consistent evaluation
"""

import os
import sys


# ============================================================
# HEURISTIC WEIGHT CONSTANTS (nneonneo-inspired, CMA-ES tuned)
# ============================================================
# Sources: nneonneo/2048-ai (CMA-ES optimized), Petr Morávek patches
# These weights were derived from meta-optimization across 10,000+ games

EMPTY_WEIGHT = 270.0     # Empty cells — by far the most critical (nneonneo: ~270)
MONO_WEIGHT = 47.0       # Monotonicity violation penalty (nneonneo: ~47)
MERGE_WEIGHT = 11.0      # Adjacent equal tile merge bonus (nneonneo: ~11)
SMOOTH_WEIGHT = 3.0      # Smoothness: penalize large adjacent differences
MAX_TILE_WEIGHT = 1.0    # Quadratic max tile bonus


def compute_row_heuristic(row_val: int) -> float:
    """
    Compute heuristic score for a single 16-bit packed row.
    
    This is the SAME evaluation used for both rows AND columns.
    The table is symmetric — it doesn't care about position on the board.
    Board-level 2D heuristics (corner, snake, wall mono) are computed
    separately in evaluate_board_fast() in engine.cpp.
    
    row_val: 16-bit integer, cells packed as 4 nybbles.
    Each nybble = log2(tile_value), 0 = empty.
    """
    cells = [
        (row_val >> 0) & 0xF,
        (row_val >> 4) & 0xF,
        (row_val >> 8) & 0xF,
        (row_val >> 12) & 0xF,
    ]
    
    score = 0.0
    
    # 1. EMPTY CELLS BONUS — Most important heuristic (~50% of total eval)
    # Each empty cell is extremely valuable. Research shows this single 
    # heuristic dominates all others for high scores.
    empty = sum(1 for c in cells if c == 0)
    score += empty * EMPTY_WEIGHT
    
    # 2. MONOTONICITY — Second most important
    # Penalize violations of monotonic ordering.
    # Key insight from nneonneo: scale penalty by tile_value² so that
    # breaking ordering of large tiles is catastrophically expensive,
    # but small tile ordering violations are cheap.
    mono_left = 0.0   # Penalty if not monotonically increasing left→right
    mono_right = 0.0   # Penalty if not monotonically increasing right→left
    for i in range(3):
        a, b = cells[i], cells[i + 1]
        if a > b and b != 0:
            # a > b but should be a ≤ b for left-increasing
            mono_right += float(a - b) * float(a)  # Scale by larger tile²
        elif a < b and a != 0:
            # a < b but should be a ≥ b for right-increasing
            mono_left += float(b - a) * float(b)
    # Take the best direction (minimum penalty), apply weight
    score -= min(mono_left, mono_right) * MONO_WEIGHT
    
    # 3. MERGE POTENTIAL — Reward adjacent equal tiles
    # Weighted by tile_value² — merging two 1024s >>> merging two 2s
    for i in range(3):
        if cells[i] != 0 and cells[i] == cells[i + 1]:
            score += float(cells[i]) * float(cells[i]) * MERGE_WEIGHT
    
    # 4. SMOOTHNESS — Penalize large differences between adjacent tiles
    # Helps maintain a gradient structure
    for i in range(3):
        if cells[i] != 0 and cells[i + 1] != 0:
            score -= abs(cells[i] - cells[i + 1]) * SMOOTH_WEIGHT
    
    # 5. MAX TILE VALUE — Quadratic bonus for large tiles
    max_cell = max(cells)
    score += float(max_cell) * float(max_cell) * MAX_TILE_WEIGHT
    
    return score


def generate_heuristic_table():
    """Generate the heuristic lookup table header file for the C++ engine."""
    
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "heuristic_table.h")
    
    header_lines = [
        "// Auto-generated Heuristic Tables for 2048 C++ Engine",
        "// nneonneo-inspired weights (CMA-ES tuned)",
        f"// Weights: EMPTY={EMPTY_WEIGHT}, MONO={MONO_WEIGHT}, MERGE={MERGE_WEIGHT}, SMOOTH={SMOOTH_WEIGHT}, MAX={MAX_TILE_WEIGHT}",
        "// DO NOT EDIT DIRECTLY — regenerate with: python3 precompute_heuristics.py",
        "#pragma once",
        "",
    ]
    
    # Compute the base heuristic table (symmetric for rows and columns)
    print("Computing base heuristic table (65536 entries)...")
    base_table = []
    for row_val in range(65536):
        base_table.append(compute_row_heuristic(row_val))
    
    # Generate 4 row tables and 4 column tables
    # All use the same base heuristic — 2D spatial awareness is handled
    # by board-level functions in engine.cpp (corner, snake, wall mono, etc.)
    print("Writing row tables...")
    for row_idx in range(4):
        header_lines.append(f"constexpr float ROW{row_idx}_HEURISTIC_TABLE[65536] = {{")
        values = [f"{base_table[i]:.1f}f" for i in range(65536)]
        # Write in chunks to avoid massive single lines
        for chunk_start in range(0, 65536, 256):
            chunk_end = min(chunk_start + 256, 65536)
            header_lines.append("    " + ", ".join(values[chunk_start:chunk_end]) + ",")
        header_lines.append("};")
        header_lines.append("")
    
    print("Writing column tables...")
    for col_idx in range(4):
        header_lines.append(f"constexpr float COL{col_idx}_HEURISTIC_TABLE[65536] = {{")
        values = [f"{base_table[i]:.1f}f" for i in range(65536)]
        for chunk_start in range(0, 65536, 256):
            chunk_end = min(chunk_start + 256, 65536)
            header_lines.append("    " + ", ".join(values[chunk_start:chunk_end]) + ",")
        header_lines.append("};")
        header_lines.append("")
    
    with open(output_path, "w") as f:
        f.write("\n".join(header_lines))
    
    file_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f"✅ Generated {output_path}")
    print(f"   File size: {file_size:.1f} MB")
    print(f"   8 tables × 65536 entries = {8 * 65536:,} total entries")
    
    # Print some sample evaluations for sanity checking
    print("\n📊 Sample evaluations:")
    test_cases = [
        (0x0000, "Empty row"),
        (0x1111, "2 2 2 2"),
        (0x1234, "2 4 8 16 (monotonic)"),
        (0x4321, "16 8 4 2 (reverse mono)"),
        (0x4400, "  16 16 (merge)"),
        (0xCBA9, "4096 2048 1024 512 (perfect chain)"),
    ]
    for val, desc in test_cases:
        h = compute_row_heuristic(val)
        print(f"   {desc:30s}  →  {h:>10.1f}")


if __name__ == "__main__":
    generate_heuristic_table()
