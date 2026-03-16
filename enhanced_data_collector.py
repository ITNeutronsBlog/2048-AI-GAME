"""
Enhanced 2048 AI Data Collection Module
Comprehensive gameplay recording for machine learning and analysis

ENHANCED FEATURES:
- All heuristic component scores per move
- All move evaluations (not just chosen)
- Board state hash for position identification
- Game session summaries

BACKWARD COMPATIBLE with existing gameplay_data.csv format
"""

import csv
import os
from datetime import datetime
import uuid
import numpy as np
import time
import hashlib


def get_game_phase(grid):
    """Determine current game phase for data recording."""
    max_tile = np.max(grid)
    if max_tile >= 4096:
        return "ENDGAME"
    elif max_tile >= 2048:
        return "LATE"
    elif max_tile >= 1024:
        return "MID"
    else:
        return "EARLY"


def compute_board_hash(grid):
    """
    Compute a hash for the board state for position identification.
    Uses MD5 for speed (collision resistance not critical here).
    """
    # Convert grid to bytes and hash
    grid_bytes = grid.tobytes()
    return hashlib.md5(grid_bytes).hexdigest()[:12]


def is_corner_locked(grid):
    """Check if max tile is in a corner position."""
    max_tile = np.max(grid)
    if max_tile == 0:
        return True
    max_pos = np.unravel_index(np.argmax(grid), grid.shape)
    corners = [(0, 0), (0, 3), (3, 0), (3, 3)]
    return max_pos in corners


def get_max_tile_position(grid):
    """Get position of max tile as string 'row,col'."""
    max_pos = np.unravel_index(np.argmax(grid), grid.shape)
    return f"{max_pos[0]},{max_pos[1]}"


class EnhancedGameDataCollector:
    """
    Comprehensive data collector with detailed metrics for each move.
    Records heuristic breakdowns, all move evaluations, and timing info.
    """
    
    # Extended CSV header - backward compatible (first 23 columns match old format)
    HEADER = [
        # Original columns (1-23) - BACKWARD COMPATIBLE
        'c0r0', 'c0r1', 'c0r2', 'c0r3',
        'c1r0', 'c1r1', 'c1r2', 'c1r3',
        'c2r0', 'c2r1', 'c2r2', 'c2r3',
        'c3r0', 'c3r1', 'c3r2', 'c3r3',
        'action', 'score', 'max_tile', 'game_phase',
        'game_id', 'move_number', 'timestamp',
        
        # NEW columns (24+) - Enhanced metrics
        'board_hash',           # Position identification
        'empty_cells',          # Count of empty cells (0-16)
        'corner_locked',        # 1=yes, 0=no
        'max_tile_position',    # "row,col" format
        
        # Heuristic scores (normalized 0-1)
        'h_snake_pattern',
        'h_monotonicity',
        'h_smoothness',
        'h_corner_lock',
        'h_merge_potential',
        'h_tile_clustering',
        'h_edge_trap',
        'h_wall_hugging',
        
        # Move evaluations (expectimax values)
        'move_up_value',
        'move_down_value',
        'move_left_value',
        'move_right_value',
        'chosen_move_value',
        
        # Performance metrics
        'search_depth',
        'computation_time_ms'
    ]
    
    BUFFER_SIZE = 50
    
    def __init__(self, output_file='enhanced_gameplay_data.csv', output_dir=None):
        if output_dir is None:
            output_dir = os.path.dirname(os.path.abspath(__file__))
        
        self.filepath = os.path.join(output_dir, output_file)
        self.game_id = None
        self.move_number = 0
        self.total_moves_recorded = 0
        self._buffer = []
        self.game_start_time = None
        
        # Track per-game stats for summary
        self.game_stats = {}
        
        self._ensure_file_exists()
    
    def _ensure_file_exists(self):
        """Create CSV file with header if it doesn't exist."""
        if not os.path.exists(self.filepath):
            with open(self.filepath, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(self.HEADER)
            print(f"📊 Created enhanced data file: {self.filepath}")
    
    def _flush_buffer(self):
        """Write buffered data to disk."""
        if self._buffer:
            with open(self.filepath, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerows(self._buffer)
            self._buffer = []
    
    def start_new_game(self):
        """Start recording a new game session."""
        self._flush_buffer()
        self.game_id = str(uuid.uuid4())[:8]
        self.move_number = 0
        self.game_start_time = time.time()
        self.game_stats = {
            'min_empty_cells': 16,
            'total_empty_cells': 0,
            'corner_lock_moves': 0,
            'total_moves': 0,
            'computation_times': []
        }
        return self.game_id
    
    def record_move(self, grid, action, score, max_tile=None,
                   heuristic_scores=None, move_values=None,
                   search_depth=None, computation_time_ms=None):
        """
        Record a comprehensive move with all metrics.
        
        Args:
            grid: 4x4 numpy array of the board state BEFORE the move
            action: Move taken (0=UP, 1=DOWN, 2=LEFT, 3=RIGHT)
            score: Current game score
            max_tile: Maximum tile value (computed if not provided)
            heuristic_scores: Dict of heuristic component scores
            move_values: Dict of move evaluation scores {0: val, 1: val, ...}
            search_depth: Depth used for expectimax search
            computation_time_ms: Time taken to compute this move
        """
        if self.game_id is None:
            self.start_new_game()
        
        self.move_number += 1
        
        # Compute basic metrics
        if max_tile is None:
            max_tile = int(np.max(grid))
        
        phase = get_game_phase(grid)
        empty_count = int(np.sum(grid == 0))
        corner_locked = 1 if is_corner_locked(grid) else 0
        max_pos = get_max_tile_position(grid)
        board_hash = compute_board_hash(grid)
        
        # Update game stats
        self.game_stats['min_empty_cells'] = min(self.game_stats['min_empty_cells'], empty_count)
        self.game_stats['total_empty_cells'] += empty_count
        self.game_stats['corner_lock_moves'] += corner_locked
        self.game_stats['total_moves'] += 1
        if computation_time_ms:
            self.game_stats['computation_times'].append(computation_time_ms)
        
        # Flatten grid to row-major order
        flat_grid = grid.flatten().tolist()
        
        # Extract heuristic scores (use 0 if not provided)
        h = heuristic_scores or {}
        h_snake = h.get('snake_pattern', 0)
        h_mono = h.get('monotonicity', 0)
        h_smooth = h.get('smoothness', 0)
        h_corner = h.get('corner_lock', 0)
        h_merge = h.get('merge_potential', 0)
        h_cluster = h.get('tile_clustering', 0)
        h_trap = h.get('edge_trap', 0)
        h_wall = h.get('wall_hugging', 0)
        
        # Extract move values (use None if not provided)
        mv = move_values or {}
        mv_up = mv.get(0, None)
        mv_down = mv.get(1, None)
        mv_left = mv.get(2, None)
        mv_right = mv.get(3, None)
        mv_chosen = mv.get(action, None)
        
        # Build row
        row = flat_grid + [
            action,
            score,
            max_tile,
            phase,
            self.game_id,
            self.move_number,
            datetime.now().isoformat(),
            
            # Enhanced metrics
            board_hash,
            empty_count,
            corner_locked,
            max_pos,
            
            # Heuristic scores
            f"{h_snake:.4f}" if h_snake else '',
            f"{h_mono:.4f}" if h_mono else '',
            f"{h_smooth:.4f}" if h_smooth else '',
            f"{h_corner:.4f}" if h_corner else '',
            f"{h_merge:.4f}" if h_merge else '',
            f"{h_cluster:.4f}" if h_cluster else '',
            f"{h_trap:.4f}" if h_trap else '',
            f"{h_wall:.4f}" if h_wall else '',
            
            # Move values
            f"{mv_up:.4f}" if mv_up is not None else '',
            f"{mv_down:.4f}" if mv_down is not None else '',
            f"{mv_left:.4f}" if mv_left is not None else '',
            f"{mv_right:.4f}" if mv_right is not None else '',
            f"{mv_chosen:.4f}" if mv_chosen is not None else '',
            
            # Performance
            search_depth if search_depth else '',
            f"{computation_time_ms:.2f}" if computation_time_ms else ''
        ]
        
        self._buffer.append(row)
        self.total_moves_recorded += 1
        
        # Flush buffer if full
        if len(self._buffer) >= self.BUFFER_SIZE:
            self._flush_buffer()
    
    def record_game_end(self, final_score, max_tile, won=False):
        """Record game end and generate summary."""
        self._flush_buffer()
        
        # Calculate summary stats
        duration = time.time() - self.game_start_time if self.game_start_time else 0
        avg_empty = (self.game_stats['total_empty_cells'] / 
                    self.game_stats['total_moves']) if self.game_stats['total_moves'] > 0 else 0
        corner_lock_pct = (self.game_stats['corner_lock_moves'] / 
                          self.game_stats['total_moves'] * 100) if self.game_stats['total_moves'] > 0 else 0
        avg_compute = (sum(self.game_stats['computation_times']) / 
                      len(self.game_stats['computation_times'])) if self.game_stats['computation_times'] else 0
        
        print(f"📊 Game {self.game_id} Summary:")
        print(f"   Score={final_score:,}, MaxTile={max_tile}, Moves={self.move_number}")
        print(f"   Duration={duration:.1f}s, AvgEmpty={avg_empty:.2f}, CornerLock={corner_lock_pct:.1f}%")
        if avg_compute > 0:
            print(f"   AvgComputeTime={avg_compute:.1f}ms")
        
        # Save to summary file
        self._save_game_summary(final_score, max_tile, won, duration, avg_empty, corner_lock_pct, avg_compute)
        
        self.game_id = None
    
    def _save_game_summary(self, final_score, max_tile, won, duration, avg_empty, corner_lock_pct, avg_compute):
        """Save game summary to separate file."""
        summary_path = os.path.join(os.path.dirname(self.filepath), 'game_summaries.csv')
        
        summary_header = [
            'game_id', 'timestamp', 'final_score', 'max_tile', 'total_moves',
            'duration_seconds', 'avg_empty_cells', 'min_empty_cells',
            'corner_lock_percentage', 'avg_computation_time_ms', 'won'
        ]
        
        # Create file with header if needed
        if not os.path.exists(summary_path):
            with open(summary_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(summary_header)
        
        # Append summary
        with open(summary_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                self.game_id if self.game_id else 'unknown',
                datetime.now().isoformat(),
                final_score,
                max_tile,
                self.move_number,
                f"{duration:.2f}",
                f"{avg_empty:.2f}",
                self.game_stats.get('min_empty_cells', 0),
                f"{corner_lock_pct:.1f}",
                f"{avg_compute:.2f}",
                1 if won else 0
            ])
    
    def get_stats(self):
        """Return collection statistics."""
        return {
            'filepath': self.filepath,
            'total_moves': self.total_moves_recorded,
            'current_game': self.game_id,
            'current_move': self.move_number,
            'buffer_size': len(self._buffer)
        }


# Legacy wrapper for backward compatibility with existing code
class LegacyGameDataCollector:
    """
    Wrapper that provides the old interface but uses enhanced collection.
    Use this as a drop-in replacement for the original GameDataCollector.
    """
    
    def __init__(self, output_file='gameplay_data.csv', output_dir=None):
        # Use the old file format for backward compatibility
        if output_dir is None:
            output_dir = os.path.dirname(os.path.abspath(__file__))
        
        self.filepath = os.path.join(output_dir, output_file)
        self.game_id = None
        self.move_number = 0
        self.total_moves_recorded = 0
        self._buffer = []
        
        # Also use enhanced collector for detailed metrics
        self._enhanced = EnhancedGameDataCollector(
            output_file='enhanced_' + output_file,
            output_dir=output_dir
        )
        
        # Legacy header (original 23 columns)
        self.HEADER = [
            'c0r0', 'c0r1', 'c0r2', 'c0r3',
            'c1r0', 'c1r1', 'c1r2', 'c1r3',
            'c2r0', 'c2r1', 'c2r2', 'c2r3',
            'c3r0', 'c3r1', 'c3r2', 'c3r3',
            'action', 'score', 'max_tile', 'game_phase',
            'game_id', 'move_number', 'timestamp'
        ]
        self.BUFFER_SIZE = 50
        self._ensure_file_exists()
    
    def _ensure_file_exists(self):
        if not os.path.exists(self.filepath):
            with open(self.filepath, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(self.HEADER)
    
    def _flush_buffer(self):
        if self._buffer:
            with open(self.filepath, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerows(self._buffer)
            self._buffer = []
    
    def start_new_game(self):
        self._flush_buffer()
        self.game_id = str(uuid.uuid4())[:8]
        self.move_number = 0
        self._enhanced.start_new_game()
        self._enhanced.game_id = self.game_id  # Sync IDs
        return self.game_id
    
    def record_move(self, grid, action, score, max_tile=None):
        """Legacy interface - record basic move data."""
        if self.game_id is None:
            self.start_new_game()
        
        self.move_number += 1
        
        if max_tile is None:
            max_tile = int(np.max(grid))
        
        phase = get_game_phase(grid)
        flat_grid = grid.flatten().tolist()
        
        row = flat_grid + [
            action, score, max_tile, phase,
            self.game_id, self.move_number,
            datetime.now().isoformat()
        ]
        self._buffer.append(row)
        self.total_moves_recorded += 1
        
        if len(self._buffer) >= self.BUFFER_SIZE:
            self._flush_buffer()
        
        # Also record to enhanced collector (without extra metrics for now)
        self._enhanced.record_move(grid, action, score, max_tile)
    
    def record_game_end(self, final_score, max_tile, won=False):
        self._flush_buffer()
        print(f"Game {self.game_id} ended: Score={final_score}, MaxTile={max_tile}, "
              f"Moves={self.move_number}, Won={won}")
        self._enhanced.record_game_end(final_score, max_tile, won)
        self.game_id = None
    
    def get_stats(self):
        return {
            'filepath': self.filepath,
            'total_moves': self.total_moves_recorded,
            'current_game': self.game_id,
            'current_move': self.move_number
        }


if __name__ == '__main__':
    # Test the enhanced data collector
    print("Testing EnhancedGameDataCollector...")
    
    collector = EnhancedGameDataCollector('test_enhanced.csv')
    collector.start_new_game()
    
    # Create a test grid
    test_grid = np.array([
        [2, 4, 8, 16],
        [32, 64, 128, 256],
        [512, 1024, 0, 0],
        [0, 0, 0, 0]
    ])
    
    # Record some test moves with full metrics
    collector.record_move(
        test_grid, 0, 1000,
        heuristic_scores={
            'snake_pattern': 0.5,
            'monotonicity': 0.8,
            'smoothness': 0.7,
            'corner_lock': 1.0,
            'merge_potential': 0.3,
            'tile_clustering': 0.9,
            'edge_trap': 1.0,
            'wall_hugging': 0.8
        },
        move_values={0: 15.5, 1: 10.2, 2: 12.3, 3: 14.1},
        search_depth=5,
        computation_time_ms=45.2
    )
    
    collector.record_game_end(1000, 1024)
    
    print(f"✅ Stats: {collector.get_stats()}")
    print("✅ Test completed! Check test_enhanced.csv and game_summaries.csv")
