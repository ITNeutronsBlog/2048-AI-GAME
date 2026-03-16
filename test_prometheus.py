import time
import prometheus_exporter
import urllib.request

print("Starting server...")
prometheus_exporter.start_metrics_server(8000)

print("Recording metrics...")
prometheus_exporter.record_move_metrics(
    score=1337, 
    max_tile=1024, 
    empty_cells=5, 
    computation_time_ms=120.5, 
    search_depth=6, 
    total_board_value=4000,
    corner_locked=True,
    heuristic_scores={'snake_pattern': 0.85, 'monotonicity': 0.9},
    move_values={'UP': 0.5, 'RIGHT': 0.3},
    tt_size=15000,
    tt_hit_rate=0.45
)
prometheus_exporter.record_game_end_metrics(1337, won=False)

time.sleep(1)

print("Fetching metrics...")
try:
    with urllib.request.urlopen('http://localhost:8000/metrics') as response:
        metrics = response.read().decode('utf-8')
        print("--- METRICS ---")
        # Print only lines related to our exporter
        for line in metrics.split('\n'):
            if 'auto2048' in line:
                print(line)
        print("--- END ---")
except Exception as e:
    print(f"Failed to fetch metrics: {e}")
