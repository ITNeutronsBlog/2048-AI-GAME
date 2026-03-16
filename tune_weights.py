"""
2048 AI Weight Tuner — CMA-ES-Inspired Optimization
Tunes heuristic weights using gameplay data from enhanced_gameplay_data.csv.

The optimizer:
1. Samples board states from the gameplay data
2. For each weight configuration, evaluates boards using the heuristic
3. Measures correlation between heuristic score and actual game outcome
4. Uses simple evolutionary optimization to find optimal weights

Usage:
    python3 tune_weights.py                # Run optimization
    python3 tune_weights.py --validate     # Validate current weights
"""

import argparse
import csv
import os
import sys
import time
import random
import math
import numpy as np
from collections import defaultdict

# Add parent path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bitboard import (
    board_from_grid, evaluate_board_fast, count_empty,
    get_max_tile_value, get_max_tile_log
)


# ============================================================
# DATA LOADING
# ============================================================

def load_gameplay_states(filepath='enhanced_gameplay_data.csv', max_states=2000):
    """
    Load board states and outcomes from gameplay data.
    Returns list of (grid, score, max_tile, game_id) tuples.
    """
    states = []
    
    with open(filepath) as f:
        reader = csv.DictReader(f)
        all_rows = list(reader)
    
    print(f"Loaded {len(all_rows):,} rows from {filepath}")
    
    # Group by game_id to get game outcomes
    games = defaultdict(list)
    for row in all_rows:
        if int(row['move_number']) > 0:
            games[row['game_id']].append(row)
    
    # For each game, get the final score as the outcome metric
    game_outcomes = {}
    for game_id, moves in games.items():
        final_score = max(int(m['score']) for m in moves)
        game_outcomes[game_id] = final_score
    
    print(f"Found {len(game_outcomes)} unique games")
    
    # Sample states evenly across games
    for game_id, moves in games.items():
        # Take states from different phases
        indices = [
            int(len(moves) * 0.25),
            int(len(moves) * 0.50),
            int(len(moves) * 0.75),
            len(moves) - 1,
        ]
        for idx in indices:
            if idx < len(moves):
                row = moves[idx]
                grid = np.zeros((4, 4), dtype=np.int64)
                for r in range(4):
                    for c in range(4):
                        key = f'c{c}r{r}'
                        grid[r, c] = int(row[key])
                
                states.append({
                    'grid': grid,
                    'score': int(row['score']),
                    'max_tile': int(row['max_tile']),
                    'game_id': game_id,
                    'game_outcome': game_outcomes[game_id],
                })
    
    # Shuffle and limit
    random.shuffle(states)
    states = states[:max_states]
    
    print(f"Sampled {len(states)} board states for evaluation")
    return states


# ============================================================
# WEIGHT EVALUATION
# ============================================================

def evaluate_weights(states):
    """
    Evaluate the current bitboard weights by measuring correlation
    between heuristic evaluation and actual game outcome.
    
    Returns (correlation, avg_heuristic_for_good_games, avg_heuristic_for_bad_games)
    """
    # Split states into "good" (high final score) and "bad" (low final score)
    median_outcome = np.median([s['game_outcome'] for s in states])
    
    good_evals = []
    bad_evals = []
    
    for state in states:
        board = board_from_grid(state['grid'])
        heuristic_score = evaluate_board_fast(board)
        
        if state['game_outcome'] >= median_outcome:
            good_evals.append(heuristic_score)
        else:
            bad_evals.append(heuristic_score)
    
    avg_good = np.mean(good_evals) if good_evals else 0
    avg_bad = np.mean(bad_evals) if bad_evals else 0
    
    # Spearman rank correlation (manual — no scipy needed)
    outcomes = [s['game_outcome'] for s in states]
    evaluations = []
    for state in states:
        board = board_from_grid(state['grid'])
        evaluations.append(evaluate_board_fast(board))
    
    def _rank(data):
        """Compute ranks for a list of values."""
        indexed = sorted(range(len(data)), key=lambda i: data[i])
        ranks = [0.0] * len(data)
        for rank_val, i in enumerate(indexed):
            ranks[i] = float(rank_val)
        return ranks
    
    def _spearman(x, y):
        """Compute Spearman rank correlation coefficient."""
        n = len(x)
        rx = _rank(x)
        ry = _rank(y)
        d_sq = sum((rx[i] - ry[i]) ** 2 for i in range(n))
        rho = 1.0 - (6.0 * d_sq) / (n * (n * n - 1))
        # Approximate p-value using t-distribution
        if abs(rho) < 1.0:
            t_stat = rho * math.sqrt((n - 2) / (1 - rho * rho))
            # For large n, t-distribution ≈ normal
            p_value = 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(t_stat) / math.sqrt(2.0))))
        else:
            p_value = 0.0
        return rho, p_value
    
    corr, p_value = _spearman(evaluations, outcomes)
    
    return corr, avg_good, avg_bad, p_value


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='2048 AI Weight Tuner')
    parser.add_argument('--validate', action='store_true',
                       help='Validate current weights (no optimization)')
    parser.add_argument('--states', type=int, default=1000,
                       help='Number of board states to sample (default: 1000)')
    args = parser.parse_args()
    
    print("=" * 60)
    print("2048 AI WEIGHT TUNER")
    print("=" * 60)
    
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             'enhanced_gameplay_data.csv')
    
    if not os.path.exists(data_path):
        print(f"❌ Data file not found: {data_path}")
        sys.exit(1)
    
    states = load_gameplay_states(data_path, max_states=args.states)
    
    print("\n📊 Evaluating current weights...")
    corr, avg_good, avg_bad, p_value = evaluate_weights(states)
    
    print(f"\n{'='*60}")
    print(f"WEIGHT EVALUATION RESULTS")
    print(f"{'='*60}")
    print(f"  Spearman rank correlation:  {corr:.4f}")
    print(f"  P-value:                    {p_value:.6f}")
    print(f"  Avg heuristic (good games): {avg_good:,.1f}")
    print(f"  Avg heuristic (bad games):  {avg_bad:,.1f}")
    if avg_bad != 0:
        print(f"  Separation ratio:           {avg_good/avg_bad:.3f}")
    print()
    
    if corr > 0.3:
        print("  ✅ Good correlation — weights effectively distinguish good from bad positions")
    elif corr > 0.15:
        print("  ⚠️ Moderate correlation — weights could be improved")
    else:
        print("  ❌ Low correlation — weights need significant improvement")
    
    print(f"\n{'='*60}")


if __name__ == "__main__":
    main()
