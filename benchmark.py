"""
2048 AI Benchmark Runner
Plays headless games using the bitboard engine + expectimax
to measure AI performance without needing a browser.

Usage:
    python3 benchmark.py                  # Run 10 games (default)
    python3 benchmark.py --games 50       # Run 50 games
    python3 benchmark.py --games 5 -v     # Run 5 games with verbose output
    python3 benchmark.py --cpp            # Use the C++ backend
"""

import argparse
import time
import sys
import numpy as np
from collections import defaultdict
from typing import Dict

from bitboard import (
    init_board, board_to_grid, execute_move, spawn_tile,
    count_empty, get_max_tile_value, is_game_over,
    evaluate_board_fast
)
import expectimax
import importlib.util
import os

# Dynamically load the cpp_engine module (since folder starts with a number)
spec = importlib.util.spec_from_file_location("cpp_engine", os.path.join(os.path.dirname(__file__), "2048_Auto_Cpp_Backend", "cpp_engine.py"))
cpp_engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cpp_engine)


def play_game(verbose: bool = False, use_cpp: bool = False) -> Dict:
    """
    Play a single headless game and return stats.
    
    Args:
        verbose: print board states
        use_cpp: use the ultra-fast C++ backend
    
    Returns dict with:
        score, max_tile, moves, duration_seconds, moves_per_second
    """
    board = init_board()
    score = 0
    moves = 0
    start_time = time.time()
    
    while not is_game_over(board):
        grid = board_to_grid(board)
        
        if use_cpp:
            best_move = cpp_engine.get_best_move(grid)
            move_scores = None # C++ engine doesn't return scores
        else:
            best_move, move_scores = expectimax.get_best_move(grid)
        
        if best_move is None:
            break
        
        new_board, points, changed = execute_move(board, best_move)
        
        if not changed:
            # Shouldn't happen if get_best_move works correctly
            # Try any valid move
            for d in range(4):
                new_board, points, changed = execute_move(board, d)
                if changed:
                    break
            if not changed:
                break
        
        score += points
        board = spawn_tile(new_board)
        moves += 1
        
        if verbose and moves % 50 == 0:
            max_tile = get_max_tile_value(board)
            empty = count_empty(board)
            elapsed = time.time() - start_time
            mps = moves / elapsed if elapsed > 0 else 0
            print(f"  Move {moves:4d} | Score: {score:>8,} | "
                  f"Max: {max_tile:>5} | Empty: {empty:>2} | "
                  f"Speed: {mps:.1f} moves/s")
    
    duration = time.time() - start_time
    max_tile = get_max_tile_value(board)
    
    return {
        'score': score,
        'max_tile': max_tile,
        'moves': moves,
        'duration_seconds': duration,
        'moves_per_second': moves / duration if duration > 0 else 0,
    }


def run_benchmark(num_games: int = 10, verbose: bool = False, use_cpp: bool = False):
    """
    Run multiple games and report aggregate statistics.
    """
    print("=" * 70)
    if use_cpp:
        cpp_engine._engine.init_engine() # Initialize C++ engine
        print("🚀 Using C++ Native Engine (Ultra-Fast) 🚀")
    else:
        print("🐍 Using Pure Python Engine 🐍")
    print("=" * 70)
    print(f"2048 AI BENCHMARK — {num_games} Games")
    print("=" * 70)
    print()
    
    results = []
    tile_counter = defaultdict(int)
    start_total = time.time()
    
    for i in range(num_games):
        if use_cpp:
            cpp_engine.clear_transposition_table() # reset cache per game
        else:
            expectimax.tt.clear()  # Clear TT per game
            
        if verbose:
            print(f"\n--- Game {i+1}/{num_games} ---")
        
        result = play_game(verbose=verbose, use_cpp=use_cpp)
        results.append(result)
        tile_counter[result['max_tile']] += 1
        
        # Print per-game summary
        print(f"Game {i+1:3d}: Score={result['score']:>8,} | "
              f"MaxTile={result['max_tile']:>5} | "
              f"Moves={result['moves']:>4} | "
              f"Time={result['duration_seconds']:.1f}s | "
              f"Speed={result['moves_per_second']:.1f} m/s")
    
    total_time = time.time() - start_total
    
    # Aggregate statistics
    scores = [r['score'] for r in results]
    tiles = [r['max_tile'] for r in results]
    moves_list = [r['moves'] for r in results]
    speeds = [r['moves_per_second'] for r in results]
    
    print()
    print("=" * 70)
    print("AGGREGATE RESULTS")
    print("=" * 70)
    print()
    
    print(f"📊 Score Statistics:")
    print(f"   Average:  {np.mean(scores):>10,.0f}")
    print(f"   Median:   {np.median(scores):>10,.0f}")
    print(f"   Best:     {max(scores):>10,}")
    print(f"   Worst:    {min(scores):>10,}")
    print(f"   Std Dev:  {np.std(scores):>10,.0f}")
    
    print(f"\n🏆 Max Tile Distribution:")
    for tile in sorted(tile_counter.keys(), reverse=True):
        count = tile_counter[tile]
        pct = count / num_games * 100
        bar = "█" * int(pct / 2)
        print(f"   {tile:>5}: {count:>3} games ({pct:5.1f}%) {bar}")
    
    # Tile achievement rates
    print(f"\n📈 Tile Achievement Rates:")
    thresholds = [512, 1024, 2048, 4096, 8192, 16384, 32768]
    for threshold in thresholds:
        achieved = sum(1 for t in tiles if t >= threshold)
        pct = achieved / num_games * 100
        print(f"   ≥ {threshold:>5}: {achieved:>3}/{num_games} ({pct:5.1f}%)")
    
    print(f"\n⏱️ Performance:")
    print(f"   Total time:      {total_time:.1f}s")
    print(f"   Avg time/game:   {total_time/num_games:.1f}s")
    print(f"   Avg moves/game:  {np.mean(moves_list):.0f}")
    print(f"   Avg speed:       {np.mean(speeds):.1f} moves/sec")
    
    print()
    print("=" * 70)
    
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='2048 AI Benchmark')
    parser.add_argument('--games', '-n', type=int, default=10,
                        help='Number of games to play (default: 10)')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Verbose output (print board state every 50 moves)')
    parser.add_argument('--cpp', action='store_true', help='Use the ultra-fast C++ Engine.')
    args = parser.parse_args()
    
    run_benchmark(num_games=args.games, verbose=args.verbose, use_cpp=args.cpp)
