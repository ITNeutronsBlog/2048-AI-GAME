#!/usr/bin/env python3
"""
2048 AI — Automated Game Player
Connects to the browser-based 2048 game and plays using
Expectimax search with bitboard engine.

Usage:
    1. Start Chrome with remote debugging (see setup instructions below)
    2. Run: python3 auto2048.pyw
"""

import sys
import os
import time
import json
import numpy as np
from typing import Optional

# Selenium imports
from selenium import webdriver
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.common.by import By
from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options

# WebDriver manager
try:
    from webdriver_manager.chrome import ChromeDriverManager
except ImportError:
    print("Installing webdriver-manager...")
    os.system("pip install webdriver-manager")
    from webdriver_manager.chrome import ChromeDriverManager

# AI modules
from expectimax import get_best_move, get_move_analysis, get_adaptive_depth, get_tt_stats
from heuristics import evaluate_board, get_heuristic_breakdown
import argparse

import importlib.util

# Dynamically load the cpp_engine module
spec = importlib.util.spec_from_file_location("cpp_engine", os.path.join(os.path.dirname(__file__), "2048_Auto_Cpp_Backend", "cpp_engine.py"))
cpp_engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cpp_engine)

# Data collectors
from data_collector import GameDataCollector
from enhanced_data_collector import EnhancedGameDataCollector
import prometheus_exporter

# ============================================================
# CONSTANTS
# ============================================================

GAME_URL = "https://itamizhan.com/games/2048"
IFRAME_CLASS = "game-2048-iframe"
MOVE_DELAY = 0.08  # Seconds between moves
PAGE_LOAD_DELAY = 3.0
IFRAME_READY_DELAY = 1.0

KEYMAP = {
    0: Keys.ARROW_UP,
    1: Keys.ARROW_DOWN,
    2: Keys.ARROW_LEFT,
    3: Keys.ARROW_RIGHT,
}

MOVE_NAMES = ['UP', 'DOWN', 'LEFT', 'RIGHT']


# ============================================================
# BROWSER HELPERS
# ============================================================

def try_keep_playing(driver) -> None:
    """Click 'Keep Playing' button if visible (after reaching 2048)."""
    try:
        keep_button = driver.find_element(By.CLASS_NAME, "keep-playing-button")
        keep_button.click()
    except Exception:
        pass


def try_retry_game(driver) -> None:
    """Click retry button to start a new game."""
    try:
        retry_button = driver.find_element(By.CLASS_NAME, "retry-button")
        retry_button.click()
    except Exception:
        pass


def read_game_state(driver) -> Optional[dict]:
    """
    Read game state from the browser's gameManager object.
    Returns parsed state dict or None if game not ready.
    """
    raw = driver.execute_script("""
        if (window.gameManager) {
            var gm = window.gameManager;
            var cells = gm.grid.cells;
            var state = {
                'score': gm.score,
                'over': gm.over,
                'won': gm.won,
                'keepPlaying': gm.keepPlaying,
                'grid': {'cells': []}
            };
            for (var x = 0; x < 4; x++) {
                var col = [];
                for (var y = 0; y < 4; y++) {
                    col.push(cells[x][y] ? {'value': cells[x][y].value} : null);
                }
                state.grid.cells.push(col);
            }
            return JSON.stringify(state);
        }
        return null;
    """)
    
    if raw is None:
        return None
    
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def parse_grid(state: dict) -> np.ndarray:
    """Extract 4x4 numpy grid from game state dict."""
    grid = np.zeros((4, 4), dtype=np.int64)
    for r in range(4):
        for c in range(4):
            cell = state['grid']['cells'][c][r]
            if cell:
                grid[r, c] = cell['value']
    return grid


# ============================================================
# SETUP
# ============================================================

def setup_browser() -> webdriver.Chrome:
    """Connect to Chrome with remote debugging."""
    print("=" * 70)
    print("2048 AI - SETUP")
    print("=" * 70)
    print()
    print("This script connects to your actual Chrome browser to use your")
    print("existing Google login session.")
    print()
    print("FIRST TIME SETUP:")
    print("-" * 50)
    print("1. Close ALL Chrome windows completely (run: pkill -9 'Google Chrome')")
    print("2. Open Terminal and run this command:")
    print()
    print('   /Applications/Google\\ Chrome.app/Contents/MacOS/Google\\ Chrome '
          '--remote-debugging-port=9222 --user-data-dir=/tmp/chrome-debug-profile')
    print()
    print("3. Chrome will open. Log into https://itamizhan.com with Google")
    print("4. Keep Chrome open and come back here")
    print("-" * 50)
    print()
    
    input("Press ENTER when Chrome is running with remote debugging...")
    
    chrome_options = Options()
    chrome_options.add_experimental_option("debuggerAddress", "127.0.0.1:9222")
    
    try:
        print("\nConnecting to Chrome...")
        driver = webdriver.Chrome(
            service=Service(ChromeDriverManager().install()),
            options=chrome_options
        )
        print("✅ Successfully connected to Chrome!")
        return driver
    except Exception as e:
        print(f"\n❌ Error: Could not connect to Chrome: {e}")
        print("Make sure you started Chrome with the remote debugging command.")
        sys.exit(1)


def navigate_to_game(driver) -> None:
    """Navigate to 2048 game and switch to iframe."""
    print("\nNavigating to 2048 game...")
    driver.get(GAME_URL)
    time.sleep(PAGE_LOAD_DELAY)
    
    print("Switching to game iframe...")
    iframe = driver.find_element(By.CLASS_NAME, IFRAME_CLASS)
    driver.switch_to.frame(iframe)
    time.sleep(IFRAME_READY_DELAY)
    print("✅ Ready to play!\n")


# ============================================================
# DATA COLLECTION
# ============================================================

def init_collectors():
    """Initialize both data collectors."""
    legacy = GameDataCollector()
    enhanced = EnhancedGameDataCollector()
    legacy.start_new_game()
    enhanced.start_new_game()
    print(f"📊 Data collection enabled:")
    print(f"   Legacy:   {legacy.filepath}")
    print(f"   Enhanced: {enhanced.filepath}")
    return legacy, enhanced


# ============================================================
# MAIN GAME LOOP
# ============================================================

def main():
    """Main entry point — connects to browser and starts playing."""
    parser = argparse.ArgumentParser(description="Automated 2048 Player")
    parser.add_argument("--cpp", action="store_true", help="Use the ultra-fast C++ Engine")
    global args
    args = parser.parse_args()
    
    if args.cpp:
        print("🚀 Starting in C++ NATIVE ENGINE Mode 🚀")
        cpp_engine._engine.init_engine()
    else:
        print("🐍 Starting in Pure Python Engine Mode 🐍")

    driver = setup_browser()
    navigate_to_game(driver)
    
    # Start Prometheus stats server
    prometheus_exporter.start_metrics_server(port=8000)
    
    legacy_collector, enhanced_collector = init_collectors()
    
    move_count = 0
    game_over_shown = False
    
    print("🎮 Starting AI player...\n")
    
    while True:
        # Check for game over / win overlay
        try:
            element = driver.find_element(By.CLASS_NAME, 'game-message')
            display = element.value_of_css_property('display')
            if display != 'none':
                try_keep_playing(driver)
        except Exception:
            pass
        
        # Read game state
        state = read_game_state(driver)
        if state is None:
            time.sleep(0.5)
            continue
        
        grid = parse_grid(state)
        current_score = state['score']
        max_tile = int(np.max(grid))
        
        # Handle game over
        if state.get('over', False) and not state.get('keepPlaying', False):
            if not game_over_shown:
                print(f"\n{'='*50}")
                print(f"GAME OVER!")
                print(f"Final Score: {current_score:,}")
                print(f"Max Tile: {max_tile}")
                print(f"Total Moves: {move_count}")
                print(f"{'='*50}")
                game_over_shown = True
                
                legacy_collector.record_game_end(current_score, max_tile)
                enhanced_collector.record_game_end(current_score, max_tile)
                prometheus_exporter.record_game_end_metrics(current_score, won=(max_tile >= 2048))
                
                # Start new game
                try:
                    driver.switch_to.default_content()
                    time.sleep(0.5)
                    iframe = driver.find_element(By.CLASS_NAME, IFRAME_CLASS)
                    driver.switch_to.frame(iframe)
                    try_retry_game(driver)
                    print("Starting new game...")
                    game_over_shown = False
                    move_count = 0
                    legacy_collector.start_new_game()
                    enhanced_collector.start_new_game()
                    time.sleep(2)
                except Exception:
                    pass
            else:
                time.sleep(1)
            continue
        else:
            game_over_shown = False
        
        # Compute best move
        move_start = time.time()
        
        if args.cpp:
            best_move = cpp_engine.get_best_move(grid)
            analysis = f"(C++ Engine evaluated {best_move})"
        else:
            analysis, best_move = get_move_analysis(grid)
        computation_ms = (time.time() - move_start) * 1000
        
        if best_move is None:
            print("No valid moves available!")
            time.sleep(0.5)
            continue
        
        # Get heuristic breakdown for data collection
        total_score, heuristic_scores = evaluate_board(grid)
        _, move_values = get_best_move(grid)
        
        move_count += 1
        
        # Print move info periodically
        if move_count % 10 == 0:
            print(f"\nMove #{move_count} | Score: {current_score:,} | "
                  f"Max Tile: {max_tile} | Compute: {computation_ms:.0f}ms")
            print(analysis)
        
        # Record data
        legacy_collector.record_move(grid, best_move, current_score, max_tile)
        enhanced_collector.record_move(
            grid, best_move, current_score, max_tile,
            heuristic_scores=heuristic_scores,
            move_values={i: v for i, v in enumerate([
                move_values.get('UP'), move_values.get('DOWN'),
                move_values.get('LEFT'), move_values.get('RIGHT')
            ]) if v is not None},
            search_depth=get_adaptive_depth(grid),
            computation_time_ms=computation_ms
        )
        
        # Extract new metrics
        total_board_val = int(np.sum(grid))
        # Corner checked via: is max tile at position [0, 3]
        max_pos = np.unravel_index(np.argmax(grid), grid.shape)
        corner_locked = (max_pos == (0, 3))
        
        tt_s, tt_hr = get_tt_stats()
        
        # Format move values for Grafana labels
        move_vals_dict = {
            'UP': move_values.get(0, -1),
            'DOWN': move_values.get(1, -1),
            'LEFT': move_values.get(2, -1),
            'RIGHT': move_values.get(3, -1)
        }
        
        # Update prometheus metrics
        prometheus_exporter.record_move_metrics(
            score=current_score,
            max_tile=max_tile,
            empty_cells=int(np.sum(grid == 0)),
            computation_time_ms=computation_ms,
            search_depth=get_adaptive_depth(grid),
            total_board_value=total_board_val,
            corner_locked=corner_locked,
            heuristic_scores=heuristic_scores,
            move_values=move_vals_dict,
            tt_size=tt_s,
            tt_hit_rate=tt_hr
        )
        
        # Execute the move
        ActionChains(driver).send_keys(KEYMAP[best_move]).perform()
        time.sleep(MOVE_DELAY)


if __name__ == '__main__':
    main()