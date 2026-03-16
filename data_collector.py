"""
2048 AI Data Collection Module
Records gameplay data for machine learning training

Each move is recorded as:
- Board state (16 cells, row-major order)
- Action taken (0=UP, 1=DOWN, 2=LEFT, 3=RIGHT)
- Current score
- Max tile on board
- Game phase (EARLY/MID/LATE/ENDGAME)
- Game ID
- Timestamp
"""

import csv
import os
from datetime import datetime
import uuid
import numpy as np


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


class GameDataCollector:
    """Collects and saves gameplay data to CSV for ML training."""
    
    # CSV header
    HEADER = [
        'c0r0', 'c0r1', 'c0r2', 'c0r3',
        'c1r0', 'c1r1', 'c1r2', 'c1r3',
        'c2r0', 'c2r1', 'c2r2', 'c2r3',
        'c3r0', 'c3r1', 'c3r2', 'c3r3',
        'action', 'score', 'max_tile', 'game_phase',
        'game_id', 'move_number', 'timestamp'
    ]
    
    # Buffer size - write to disk every N moves for performance
    BUFFER_SIZE = 50
    
    def __init__(self, output_file='gameplay_data.csv', output_dir=None):
        """
        Initialize the data collector.
        
        Args:
            output_file: Name of the CSV file
            output_dir: Directory to save the file (defaults to script directory)
        """
        if output_dir is None:
            output_dir = os.path.dirname(os.path.abspath(__file__))
        
        self.filepath = os.path.join(output_dir, output_file)
        self.game_id = None
        self.move_number = 0
        self.total_moves_recorded = 0
        self._buffer = []  # In-memory buffer for performance
        
        # Create file with header if it doesn't exist
        self._ensure_file_exists()
    
    def _ensure_file_exists(self):
        """Create CSV file with header if it doesn't exist."""
        if not os.path.exists(self.filepath):
            with open(self.filepath, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(self.HEADER)
            print(f"Created new data file: {self.filepath}")
    
    def _flush_buffer(self):
        """Write buffered data to disk."""
        if self._buffer:
            with open(self.filepath, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerows(self._buffer)
            self._buffer = []
    
    def start_new_game(self):
        """Start recording a new game session."""
        self._flush_buffer()  # Flush any pending data
        self.game_id = str(uuid.uuid4())[:8]  # Short unique ID
        self.move_number = 0
        return self.game_id
    
    def record_move(self, grid, action, score, max_tile=None):
        """
        Record a single move (buffered for performance).
        
        Args:
            grid: 4x4 numpy array of the board state BEFORE the move
            action: Move taken (0=UP, 1=DOWN, 2=LEFT, 3=RIGHT)
            score: Current game score
            max_tile: Maximum tile value (computed if not provided)
        """
        if self.game_id is None:
            self.start_new_game()
        
        self.move_number += 1
        
        # Compute max tile if not provided
        if max_tile is None:
            max_tile = int(np.max(grid))
        
        # Get game phase for tracking
        phase = get_game_phase(grid)
        
        # Flatten grid to row-major order
        flat_grid = grid.flatten().tolist()
        
        # Create row and add to buffer
        row = flat_grid + [
            action,
            score,
            max_tile,
            phase,
            self.game_id,
            self.move_number,
            datetime.now().isoformat()
        ]
        self._buffer.append(row)
        self.total_moves_recorded += 1
        
        # Flush buffer if full
        if len(self._buffer) >= self.BUFFER_SIZE:
            self._flush_buffer()
    
    def record_game_end(self, final_score, max_tile, won=False):
        """
        Record game end statistics (optional - for analysis).
        """
        self._flush_buffer()  # Ensure all moves are saved
        print(f"Game {self.game_id} ended: Score={final_score}, MaxTile={max_tile}, "
              f"Moves={self.move_number}, Won={won}")
        self.game_id = None
    
    def get_stats(self):
        """Return collection statistics."""
        return {
            'filepath': self.filepath,
            'total_moves': self.total_moves_recorded,
            'current_game': self.game_id,
            'current_move': self.move_number
        }


# Convenience function for simple integration
_collector = None

def get_collector(output_file='gameplay_data.csv'):
    """Get or create the global data collector instance."""
    global _collector
    if _collector is None:
        _collector = GameDataCollector(output_file)
    return _collector


def record_move(grid, action, score, max_tile=None):
    """Convenience function to record a move using the global collector."""
    collector = get_collector()
    collector.record_move(grid, action, score, max_tile)


def start_new_game():
    """Convenience function to start a new game in the global collector."""
    collector = get_collector()
    return collector.start_new_game()


if __name__ == '__main__':
    # Test the data collector
    print("Testing GameDataCollector...")
    
    collector = GameDataCollector('test_data.csv')
    collector.start_new_game()
    
    # Create a test grid
    test_grid = np.array([
        [2, 4, 8, 16],
        [32, 64, 128, 256],
        [512, 1024, 0, 0],
        [0, 0, 0, 0]
    ])
    
    # Record some test moves
    collector.record_move(test_grid, 0, 1000)  # UP
    collector.record_move(test_grid, 2, 1500)  # LEFT
    collector.record_move(test_grid, 3, 2000)  # RIGHT
    
    print(f"Stats: {collector.get_stats()}")
    print("Test completed! Check test_data.csv")
