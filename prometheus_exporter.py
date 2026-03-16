"""
Prometheus Metrics Exporter for 2048 AI
Exposes game state and AI performance metrics to a Prometheus scrape endpoint.
"""

from prometheus_client import start_http_server, Gauge, Counter, Histogram
import time
import threading

# Game State Metrics
CURRENT_SCORE = Gauge('auto2048_current_score', 'Current game score')
MAX_TILE = Gauge('auto2048_max_tile', 'Maximum tile currently on the board')
EMPTY_CELLS = Gauge('auto2048_empty_cells', 'Number of empty cells on the board')
TOTAL_BOARD_VALUE = Gauge('auto2048_total_board_value', 'Sum of all tiles on the board')
CORNER_LOCKED = Gauge('auto2048_corner_locked', 'Is max tile locked in a corner (1 or 0)')

# AI Performance Metrics
MOVES_TOTAL = Counter('auto2048_moves_total', 'Total number of moves made')
COMPUTATION_TIME = Gauge('auto2048_computation_time_ms', 'Time taken to compute the last move')
SEARCH_DEPTH = Gauge('auto2048_search_depth', 'AI search depth for the last move')
TT_SIZE = Gauge('auto2048_tt_size', 'Number of entries in Transposition Table')
TT_HIT_RATE = Gauge('auto2048_tt_hit_rate', 'Hit rate of Transposition Table (0.0 to 1.0)')

# Heuristics Metrics
# We use labels for different heuristic components to keep them grouped
HEURISTIC_SCORE = Gauge('auto2048_heuristic_score', 'Score from heuristic components', ['component'])
MOVE_VALUES = Gauge('auto2048_move_values', 'Expected value for each possible move', ['direction'])

# Game Summary Metrics
GAMES_TOTAL = Counter('auto2048_games_total', 'Total number of games played', ['status']) # won or lost
FINAL_SCORE = Histogram('auto2048_game_final_score', 'Final scores of completed games', buckets=(1000, 5000, 10000, 20000, 50000, 100000, 200000, 500000, 1000000, 2000000))

# Flag to ensure server is only started once
_STASTS_SERVER_STARTED = False

def start_metrics_server(port=8000):
    """Start the Prometheus metrics HTTP server."""
    global _STASTS_SERVER_STARTED
    if not _STASTS_SERVER_STARTED:
        print(f"📡 Starting Prometheus metrics server on port {port}...")
        
        # Start server in a separate daemon thread just in case, though start_http_server usually is non-blocking
        server_thread = threading.Thread(target=start_http_server, args=(port,), daemon=True)
        server_thread.start()
        
        _STASTS_SERVER_STARTED = True
        print("✅ Prometheus metrics server running at http://localhost:{}/metrics".format(port))

def record_move_metrics(score: int, max_tile: int, empty_cells: int, 
                        computation_time_ms: float, search_depth: int, 
                        total_board_value: int = 0, corner_locked: bool = False,
                        heuristic_scores: dict = None, move_values: dict = None,
                        tt_size: int = 0, tt_hit_rate: float = 0.0):
    """
    Update metrics after a move is made.
    """
    CURRENT_SCORE.set(score)
    MAX_TILE.set(max_tile)
    EMPTY_CELLS.set(empty_cells)
    TOTAL_BOARD_VALUE.set(total_board_value)
    CORNER_LOCKED.set(1 if corner_locked else 0)
    
    MOVES_TOTAL.inc()
    COMPUTATION_TIME.set(computation_time_ms)
    
    TT_SIZE.set(tt_size)
    TT_HIT_RATE.set(tt_hit_rate)
    
    if search_depth is not None:
        SEARCH_DEPTH.set(search_depth)
        
    if heuristic_scores:
        for component, score_val in heuristic_scores.items():
            HEURISTIC_SCORE.labels(component=component).set(score_val)
            
    if move_values:
        for direction, val in move_values.items():
            if val is not None and val != float('-inf'):
                MOVE_VALUES.labels(direction=direction).set(val)

def record_game_end_metrics(final_score: int, won: bool):
    """
    Record metrics at the end of a game.
    """
    status = "won" if won else "lost"
    GAMES_TOTAL.labels(status=status).inc()
    FINAL_SCORE.observe(final_score)
