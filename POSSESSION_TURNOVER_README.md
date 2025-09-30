# Possession and Turnover Detection

This module adds possession and turnover detection functionality to the basketball analysis system.

## Overview

The possession and turnover detection system analyzes ball acquisition data and team assignments to identify:

- **Possessions**: Periods when a team has control of the ball
- **Turnovers**: When a team loses possession to the opposing team

## Features

### Possession Detection
- Tracks when each team gains and loses control of the ball
- Calculates possession duration in frames
- Filters out very short possessions (configurable minimum duration)
- Handles cases where ball is lost (out of bounds, etc.)

### Turnover Detection
- Identifies when possession changes between opposing teams
- Tracks which player and team committed the turnover
- Records the exact frame when turnover occurs

### Statistics Tracking
- Team-level statistics (total possessions, turnovers, average possession time)
- Player-level statistics (individual possession counts and turnover counts)
- Real-time summary generation

## Usage

The possession and turnover detection is automatically integrated into the main analysis pipeline. When you run:

```bash
python main.py input_video.mp4
```

The system will:
1. Detect possessions and turnovers
2. Display statistics in the console
3. Draw possession/turnover indicators on the video
4. Show real-time team and player statistics

## Configuration

You can adjust detection parameters in the `PossessionAndTurnoverDetector` class:

```python
detector = PossessionAndTurnoverDetector(
    min_possession_frames=30,  # Minimum frames for valid possession
    max_gap_frames=10          # Maximum gap between possession changes
)
```

## Output

### Console Output
The system prints a summary including:
- Total possessions and turnovers for each team
- Top players by possession time
- Average possession duration

### Video Output
The video includes visual indicators:
- Green circle with "POSS" when a team has possession
- Red circle with "TO" when a turnover occurs
- Real-time statistics overlay
- Top player statistics

### Data Structures

#### Possession Event
```python
{
    'team': 1,                    # Team ID
    'player': 5,                  # Player ID
    'start_frame': 100,           # Start frame
    'end_frame': 150,             # End frame
    'duration': 51,               # Duration in frames
    'type': 'possession'          # Event type
}
```

#### Turnover Event
```python
{
    'team': 1,                    # Team that lost possession
    'player': 5,                  # Player who lost possession
    'frame': 150,                 # Frame when turnover occurred
    'type': 'turnover'            # Event type
}
```

## Integration

The module integrates seamlessly with existing components:
- Uses ball acquisition data from `BallAquisitionDetector`
- Uses team assignments from `TeamAssigner`
- Works with existing video processing pipeline
- Adds new drawer for visualization

## Testing

Run the test script to verify functionality:

```bash
python test_possession_detection.py
```

This will test the detection logic with sample data and display results.

## Files Added

- `possession_and_turnover_detector/` - Main detection module
- `drawers/possession_and_turnover_drawer.py` - Visualization drawer
- `test_possession_detection.py` - Test script
- Updated `main.py` - Integration with main pipeline
- Updated `drawers/__init__.py` - Added new drawer

## Dependencies

The module uses existing utilities and integrates with:
- `utils.bbox_utils` - For distance calculations
- `ball_aquisition` - For ball possession data
- `team_assigner` - For team assignments
- `drawers` - For visualization

No additional dependencies are required.
