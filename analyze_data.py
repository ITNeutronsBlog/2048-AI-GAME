"""
2048 Gameplay Data Analyzer
Analyzes gameplay_data.csv to identify patterns and failure points
"""
import pandas as pd
import numpy as np
from collections import Counter

def analyze_gameplay_data(filepath='gameplay_data.csv'):
    """Analyze gameplay data for patterns."""
    
    # Load data
    df = pd.read_csv(filepath, header=None)
    df.columns = [
        'c0r0', 'c0r1', 'c0r2', 'c0r3',
        'c1r0', 'c1r1', 'c1r2', 'c1r3',
        'c2r0', 'c2r1', 'c2r2', 'c2r3',
        'c3r0', 'c3r1', 'c3r2', 'c3r3',
        'action', 'score', 'max_tile', 'game_phase',
        'game_id', 'move_number', 'timestamp'
    ]
    
    print("=" * 60)
    print("2048 GAMEPLAY ANALYSIS REPORT")
    print("=" * 60)
    
    # Basic stats
    total_moves = len(df)
    unique_games = df['game_id'].nunique()
    print(f"\n📊 BASIC STATS")
    print(f"   Total moves recorded: {total_moves:,}")
    print(f"   Unique games: {unique_games}")
    
    # Action distribution
    action_names = {0: 'UP', 1: 'DOWN', 2: 'LEFT', 3: 'RIGHT'}
    action_counts = df['action'].value_counts().sort_index()
    print(f"\n🎮 MOVE DISTRIBUTION")
    for action, count in action_counts.items():
        pct = count / total_moves * 100
        print(f"   {action_names.get(action, action)}: {count:,} ({pct:.1f}%)")
    
    # Phase distribution
    print(f"\n📈 PHASE DISTRIBUTION")
    phase_counts = df['game_phase'].value_counts()
    for phase, count in phase_counts.items():
        pct = count / total_moves * 100
        print(f"   {phase}: {count:,} ({pct:.1f}%)")
    
    # Score progression by phase
    print(f"\n💰 SCORE BY PHASE")
    phase_scores = df.groupby('game_phase')['score'].agg(['min', 'max', 'mean'])
    for phase in ['EARLY', 'MID', 'LATE', 'ENDGAME']:
        if phase in phase_scores.index:
            row = phase_scores.loc[phase]
            print(f"   {phase}: {int(row['min']):,} - {int(row['max']):,} (avg: {int(row['mean']):,})")
    
    # Max tile distribution
    print(f"\n🏆 MAX TILE DISTRIBUTION")
    tile_counts = df['max_tile'].value_counts().sort_index()
    for tile, count in tile_counts.items():
        if tile >= 64:
            pct = count / total_moves * 100
            print(f"   {int(tile)}: {count:,} moves ({pct:.1f}%)")
    
    # Analyze per-game summaries
    print(f"\n📋 GAME SUMMARIES")
    for game_id in df['game_id'].unique()[:5]:  # Show first 5 games
        game_df = df[df['game_id'] == game_id]
        final_score = game_df['score'].iloc[-1]
        final_tile = game_df['max_tile'].iloc[-1]
        moves = len(game_df)
        final_phase = game_df['game_phase'].iloc[-1]
        print(f"   Game {game_id}: Score={final_score:,}, MaxTile={int(final_tile)}, Moves={moves}, Phase={final_phase}")
    
    # Pattern analysis: What moves happen in each phase?
    print(f"\n🔍 MOVES BY PHASE")
    for phase in ['EARLY', 'MID', 'LATE', 'ENDGAME']:
        phase_df = df[df['game_phase'] == phase]
        if len(phase_df) > 0:
            phase_actions = phase_df['action'].value_counts()
            top_move = action_names.get(phase_actions.index[0], str(phase_actions.index[0]))
            top_pct = phase_actions.iloc[0] / len(phase_df) * 100
            print(f"   {phase}: Top move is {top_move} ({top_pct:.1f}%)")
    
    print("\n" + "=" * 60)
    print("Analysis complete!")
    print("=" * 60)
    
    return df


if __name__ == "__main__":
    import sys
    filepath = sys.argv[1] if len(sys.argv) > 1 else 'gameplay_data.csv'
    analyze_gameplay_data(filepath)
