import sys 
sys.path.append('../')
from utils.bbox_utils import measure_distance, get_center_of_bbox

class PossessionAndTurnoverDetector:
    """
    Detects possessions and turnovers in basketball games.
    
    A possession starts when a team gains control of the ball and ends when:
    1. The opposing team gains control (turnover)
    2. A shot is made (scoring possession)
    3. The ball goes out of bounds
    4. A violation occurs
    
    A turnover occurs when a team loses possession of the ball to the opposing team
    without scoring.
    """
    
    def __init__(self, min_possession_frames=30, max_gap_frames=10):
        """
        Initialize the detector with configurable parameters.
        
        Args:
            min_possession_frames (int): Minimum frames required for a valid possession
            max_gap_frames (int): Maximum frames allowed between possession changes
        """
        self.min_possession_frames = min_possession_frames
        self.max_gap_frames = max_gap_frames
        
    def detect_possessions_and_turnovers(self, ball_acquisition, player_assignment, ball_tracks):
        """
        Detect possessions and turnovers based on ball acquisition and team assignments.
        
        Args:
            ball_acquisition (list): List indicating which player has the ball in each frame
            player_assignment (list): List of dicts mapping player_id to team_id for each frame
            ball_tracks (list): List of ball tracking data for each frame
            
        Returns:
            tuple: (possessions, turnovers, possession_stats)
                - possessions: List of possession events
                - turnovers: List of turnover events  
                - possession_stats: Dict with team and player statistics
        """
        possessions = []
        turnovers = []
        possession_stats = {
            'team_1': {'possessions': 0, 'turnovers': 0, 'total_time': 0},
            'team_2': {'possessions': 0, 'turnovers': 0, 'total_time': 0},
            'players': {}
        }
        
        current_possession = None
        possession_start_frame = None
        last_ball_holder = -1
        last_team = -1
        
        for frame_num in range(len(ball_acquisition)):
            current_ball_holder = ball_acquisition[frame_num]
            
            # Get current team if ball holder exists
            current_team = -1
            if current_ball_holder != -1 and frame_num < len(player_assignment):
                current_team = player_assignment[frame_num].get(current_ball_holder, -1)
            
            # Check for possession change
            if current_team != last_team and current_team != -1:
                # End previous possession if it exists
                if current_possession is not None and possession_start_frame is not None:
                    possession_duration = frame_num - possession_start_frame
                    
                    # Only count as valid possession if it meets minimum duration
                    if possession_duration >= self.min_possession_frames:
                        possession_event = {
                            'team': last_team,
                            'player': last_ball_holder,
                            'start_frame': possession_start_frame,
                            'end_frame': frame_num - 1,
                            'duration': possession_duration,
                            'type': 'possession'
                        }
                        possessions.append(possession_event)
                        
                        # Update team stats
                        team_key = f'team_{last_team}'
                        if team_key in possession_stats:
                            possession_stats[team_key]['possessions'] += 1
                            possession_stats[team_key]['total_time'] += possession_duration
                        
                        # Update player stats
                        if last_ball_holder not in possession_stats['players']:
                            possession_stats['players'][last_ball_holder] = {
                                'team': last_team,
                                'possessions': 0,
                                'turnovers': 0,
                                'total_time': 0
                            }
                        possession_stats['players'][last_ball_holder]['possessions'] += 1
                        possession_stats['players'][last_ball_holder]['total_time'] += possession_duration
                        
                        # Check if this is a turnover (possession change to opposing team)
                        if last_team != current_team and last_team != -1:
                            turnover_event = {
                                'team': last_team,
                                'player': last_ball_holder,
                                'frame': frame_num,
                                'type': 'turnover'
                            }
                            turnovers.append(turnover_event)
                            
                            # Update turnover stats
                            possession_stats[team_key]['turnovers'] += 1
                            possession_stats['players'][last_ball_holder]['turnovers'] += 1
                
                # Start new possession
                current_possession = {
                    'team': current_team,
                    'player': current_ball_holder,
                    'start_frame': frame_num
                }
                possession_start_frame = frame_num
            
            # Handle case where ball is lost (no holder)
            elif current_ball_holder == -1 and last_ball_holder != -1:
                # End current possession if ball is lost
                if current_possession is not None and possession_start_frame is not None:
                    possession_duration = frame_num - possession_start_frame
                    
                    if possession_duration >= self.min_possession_frames:
                        possession_event = {
                            'team': last_team,
                            'player': last_ball_holder,
                            'start_frame': possession_start_frame,
                            'end_frame': frame_num - 1,
                            'duration': possession_duration,
                            'type': 'possession'
                        }
                        possessions.append(possession_event)
                        
                        # Update stats
                        team_key = f'team_{last_team}'
                        if team_key in possession_stats:
                            possession_stats[team_key]['possessions'] += 1
                            possession_stats[team_key]['total_time'] += possession_duration
                        
                        if last_ball_holder not in possession_stats['players']:
                            possession_stats['players'][last_ball_holder] = {
                                'team': last_team,
                                'possessions': 0,
                                'turnovers': 0,
                                'total_time': 0
                            }
                        possession_stats['players'][last_ball_holder]['possessions'] += 1
                        possession_stats['players'][last_ball_holder]['total_time'] += possession_duration
                
                current_possession = None
                possession_start_frame = None
            
            # Update tracking variables
            last_ball_holder = current_ball_holder
            last_team = current_team
        
        # Handle final possession if video ends during possession
        if current_possession is not None and possession_start_frame is not None:
            possession_duration = len(ball_acquisition) - possession_start_frame
            if possession_duration >= self.min_possession_frames:
                possession_event = {
                    'team': last_team,
                    'player': last_ball_holder,
                    'start_frame': possession_start_frame,
                    'end_frame': len(ball_acquisition) - 1,
                    'duration': possession_duration,
                    'type': 'possession'
                }
                possessions.append(possession_event)
                
                # Update final stats
                team_key = f'team_{last_team}'
                if team_key in possession_stats:
                    possession_stats[team_key]['possessions'] += 1
                    possession_stats[team_key]['total_time'] += possession_duration
                
                if last_ball_holder not in possession_stats['players']:
                    possession_stats['players'][last_ball_holder] = {
                        'team': last_team,
                        'possessions': 0,
                        'turnovers': 0,
                        'total_time': 0
                    }
                possession_stats['players'][last_ball_holder]['possessions'] += 1
                possession_stats['players'][last_ball_holder]['total_time'] += possession_duration
        
        return possessions, turnovers, possession_stats
    
    def get_possession_summary(self, possession_stats):
        """
        Generate a summary of possession statistics.
        
        Args:
            possession_stats (dict): Statistics dictionary from detect_possessions_and_turnovers
            
        Returns:
            dict: Formatted summary statistics
        """
        summary = {
            'team_1': {
                'possessions': possession_stats['team_1']['possessions'],
                'turnovers': possession_stats['team_1']['turnovers'],
                'total_time': possession_stats['team_1']['total_time'],
                'avg_possession_time': 0
            },
            'team_2': {
                'possessions': possession_stats['team_2']['possessions'],
                'turnovers': possession_stats['team_2']['turnovers'],
                'total_time': possession_stats['team_2']['total_time'],
                'avg_possession_time': 0
            },
            'top_players': []
        }
        
        # Calculate average possession times
        for team in ['team_1', 'team_2']:
            if possession_stats[team]['possessions'] > 0:
                summary[team]['avg_possession_time'] = (
                    possession_stats[team]['total_time'] / possession_stats[team]['possessions']
                )
        
        # Get top players by possession time
        player_list = []
        for player_id, stats in possession_stats['players'].items():
            player_list.append({
                'player_id': player_id,
                'team': stats['team'],
                'possessions': stats['possessions'],
                'turnovers': stats['turnovers'],
                'total_time': stats['total_time'],
                'avg_time': stats['total_time'] / max(stats['possessions'], 1)
            })
        
        # Sort by total possession time
        player_list.sort(key=lambda x: x['total_time'], reverse=True)
        summary['top_players'] = player_list[:10]  # Top 10 players
        
        return summary
