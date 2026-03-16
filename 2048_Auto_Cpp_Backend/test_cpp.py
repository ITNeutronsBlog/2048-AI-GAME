import numpy as np
import time
from cpp_engine import get_best_move

def test_engine():
    # Create a simple test board
    board = np.array([
        [0, 0, 2, 4],
        [0, 2, 8, 16],
        [4, 8, 16, 32],
        [2, 4, 8, 64]
    ])
    
    print("Test board:")
    print(board)
    print("Testing C++ Engine...")
    
    start_time = time.time()
    move = get_best_move(board, time_budget=100)
    end_time = time.time()
    
    directions = {0: 'UP', 1: 'DOWN', 2: 'LEFT', 3: 'RIGHT'}
    
    print(f"Engine selected move: {move} ({directions.get(move, 'INVALID')})")
    print(f"Time taken: {(end_time - start_time) * 1000:.2f} ms")

if __name__ == "__main__":
    test_engine()
