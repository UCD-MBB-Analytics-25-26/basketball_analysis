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
    
    def __init__(self, min_possession_frames=10, max_gap_frames=8, confirm_change_frames=4):
        """
        Initialize the detector with configurable parameters.
        
        Args:
            min_possession_frames (int): Minimum frames required for a valid possession
            max_gap_frames (int): Maximum frames allowed with no holder to keep current possession alive
            confirm_change_frames (int): Consecutive frames needed to confirm a team change
        """
        self.min_possession_frames = min_possession_frames
        self.max_gap_frames = max_gap_frames
        self.confirm_change_frames = confirm_change_frames
        
    def _ensure_player_entry(self, possession_stats, player_id, team_id):
        if player_id not in possession_stats['players']:
            possession_stats['players'][player_id] = {
                'team': team_id,
                'possessions': 0,
                'turnovers': 0,
                'total_time': 0
            }

    def _resolve_team(self, frame_idx, holder_id, player_assignment, lookback_frames=8):
        """
        Resolve team for holder using current frame; if unavailable, look backwards
        up to lookback_frames to find the most recent assignment.
        """
        if holder_id == -1:
            return -1
        if 0 <= frame_idx < len(player_assignment):
            team = player_assignment[frame_idx].get(holder_id, -1)
            if team != -1:
                return team
        start = max(0, frame_idx - lookback_frames)
        for f in range(frame_idx - 1, start - 1, -1):
            team = player_assignment[f].get(holder_id, -1)
            if team != -1:
                return team
        return -1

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
        
        current_team_in_possession = -1
        current_holder_in_possession = -1
        possession_start_frame = None
        gap_frames = 0

        # If a possession ends without a confirmed opponent control (e.g., long gap),
        # remember it so that if the next possession starts with the opposing team,
        # we can still log a turnover for the previous team.
        last_ended_possession_info = None  # { 'team': int, 'player': int }

        # Track potential change to new team; require confirmation over several frames
        pending_change_team = -1
        pending_change_count = 0
        pending_change_first_frame = None
        
        num_frames = len(ball_acquisition)
        
        for frame_num in range(num_frames):
            holder = ball_acquisition[frame_num]
            team = self._resolve_team(frame_num, holder, player_assignment)

            # If we have an active possession
            if current_team_in_possession != -1:
                # Case 1: same team continues possession
                if team == current_team_in_possession and team != -1:
                    current_holder_in_possession = holder
                    gap_frames = 0
                    pending_change_team = -1
                    pending_change_count = 0
                    pending_change_first_frame = None
                    continue

                # Case 2: temporary loss of ball (no holder or unknown team)
                if team == -1:
                    gap_frames += 1

                    # Keep possession alive during short gaps
                    if gap_frames <= self.max_gap_frames:
                        continue

                    # Gap too long -> end possession just before the gap exceeded
                    end_frame = frame_num - 1
                    duration = end_frame - possession_start_frame + 1

                    # Always remember who ended the last possession (even if short)
                    last_ended_possession_info = {
                        'team': current_team_in_possession,
                        'player': current_holder_in_possession
                    }

                    if duration >= self.min_possession_frames:
                        team_key = f'team_{current_team_in_possession}'
                        possessions.append({
                            'team': current_team_in_possession,
                            'player': current_holder_in_possession,
                            'start_frame': possession_start_frame,
                            'end_frame': end_frame,
                            'duration': duration,
                            'type': 'possession'
                        })
                        if team_key in possession_stats:
                            possession_stats[team_key]['possessions'] += 1
                            possession_stats[team_key]['total_time'] += duration
                        self._ensure_player_entry(possession_stats, current_holder_in_possession, current_team_in_possession)
                        possession_stats['players'][current_holder_in_possession]['possessions'] += 1
                        possession_stats['players'][current_holder_in_possession]['total_time'] += duration
                    # Reset possession state after ending due to long gap
                    current_team_in_possession = -1
                    current_holder_in_possession = -1
                    possession_start_frame = None
                    gap_frames = 0
                    pending_change_team = -1
                    pending_change_count = 0
                    pending_change_first_frame = None
                    continue

                # Case 3: opposing team appears – start confirming change
                if team != -1 and team != current_team_in_possession:
                    if pending_change_team in (-1, team):
                        if pending_change_team == -1:
                            pending_change_first_frame = frame_num
                        pending_change_team = team
                        pending_change_count += 1
                    else:
                        # Flapping between teams; reset confirmation
                        pending_change_team = team
                        pending_change_count = 1
                        pending_change_first_frame = frame_num

                    # If confirmed change, end previous possession and start new one
                    if pending_change_count >= self.confirm_change_frames:
                        end_frame = frame_num - self.confirm_change_frames
                        if end_frame >= possession_start_frame:
                            duration = end_frame - possession_start_frame + 1

                            # Always record last ended possession (even if short)
                            last_ended_possession_info = {
                                'team': current_team_in_possession,
                                'player': current_holder_in_possession
                            }

                            if duration >= self.min_possession_frames:
                                team_key = f'team_{current_team_in_possession}'
                                possessions.append({
                                    'team': current_team_in_possession,
                                    'player': current_holder_in_possession,
                                    'start_frame': possession_start_frame,
                                    'end_frame': end_frame,
                                    'duration': duration,
                                    'type': 'possession'
                                })
                                if team_key in possession_stats:
                                    possession_stats[team_key]['possessions'] += 1
                                    possession_stats[team_key]['total_time'] += duration
                                self._ensure_player_entry(possession_stats, current_holder_in_possession, current_team_in_possession)
                                possession_stats['players'][current_holder_in_possession]['possessions'] += 1
                                possession_stats['players'][current_holder_in_possession]['total_time'] += 1 * duration

                            # Turnover credited to previous team and last holder
                            turnovers.append({
                                'team': current_team_in_possession,
                                'player': current_holder_in_possession,
                                'frame': pending_change_first_frame,
                                'type': 'turnover'
                            })
                            team_key = f'team_{current_team_in_possession}'
                            if team_key in possession_stats:
                                possession_stats[team_key]['turnovers'] += 1
                            self._ensure_player_entry(possession_stats, current_holder_in_possession, current_team_in_possession)
                            possession_stats['players'][current_holder_in_possession]['turnovers'] += 1
                            # We already accounted the turnover in this branch
                            last_ended_possession_info = None

                        # If a previous possession ended (e.g., by gap) and the new
                        # possession is with the opposing team, credit a turnover now.
                        if last_ended_possession_info is not None and last_ended_possession_info['team'] != team and last_ended_possession_info['team'] != -1:
                            prev_team_key = f"team_{last_ended_possession_info['team']}"
                            turnovers.append({
                                'team': last_ended_possession_info['team'],
                                'player': last_ended_possession_info['player'],
                                'frame': pending_change_first_frame,
                                'type': 'turnover'
                            })
                            if prev_team_key in possession_stats:
                                possession_stats[prev_team_key]['turnovers'] += 1
                            self._ensure_player_entry(possession_stats, last_ended_possession_info['player'], last_ended_possession_info['team'])
                            possession_stats['players'][last_ended_possession_info['player']]['turnovers'] += 1
                            last_ended_possession_info = None

                        # Start new possession at confirmation window start
                        current_team_in_possession = team
                        current_holder_in_possession = holder
                        possession_start_frame = pending_change_first_frame
                        gap_frames = 0
                        pending_change_team = -1
                        pending_change_count = 0
                        pending_change_first_frame = None
                    continue

            # No active possession yet – try to start one if we have a valid team
            if current_team_in_possession == -1 and team != -1:
                # Seed possession as soon as we see a valid holder
                # If a previous possession ended (e.g., due to long gap) and the
                # new possession starts with the opposing team, credit a turnover.
                if last_ended_possession_info is not None and last_ended_possession_info['team'] != team and last_ended_possession_info['team'] != -1:
                    prev_team_key = f"team_{last_ended_possession_info['team']}"
                    turnovers.append({
                        'team': last_ended_possession_info['team'],
                        'player': last_ended_possession_info['player'],
                        'frame': frame_num,
                        'type': 'turnover'
                    })
                    if prev_team_key in possession_stats:
                        possession_stats[prev_team_key]['turnovers'] += 1
                    self._ensure_player_entry(possession_stats, last_ended_possession_info['player'], last_ended_possession_info['team'])
                    possession_stats['players'][last_ended_possession_info['player']]['turnovers'] += 1
                    last_ended_possession_info = None

                current_team_in_possession = team
                current_holder_in_possession = holder
                possession_start_frame = frame_num
                gap_frames = 0
                pending_change_team = -1
                pending_change_count = 0
                pending_change_first_frame = None
                continue

        # Handle final possession if video ends during possession
        if current_team_in_possession != -1 and possession_start_frame is not None:
            end_frame = num_frames - 1
            duration = end_frame - possession_start_frame + 1
            if duration >= self.min_possession_frames:
                team_key = f'team_{current_team_in_possession}'
                possessions.append({
                    'team': current_team_in_possession,
                    'player': current_holder_in_possession,
                    'start_frame': possession_start_frame,
                    'end_frame': end_frame,
                    'duration': duration,
                    'type': 'possession'
                })
                if team_key in possession_stats:
                    possession_stats[team_key]['possessions'] += 1
                    possession_stats[team_key]['total_time'] += duration
                self._ensure_player_entry(possession_stats, current_holder_in_possession, current_team_in_possession)
                possession_stats['players'][current_holder_in_possession]['possessions'] += 1
                possession_stats['players'][current_holder_in_possession]['total_time'] += duration
        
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


    def derive_turnovers_from_holders(self, ball_acquisition, player_assignment, max_lookback_frames: int = 8):
        """
        Post-process turnovers purely from holder sequence: whenever the holder switches
        from a valid player on Team A to a valid player on Team B (A != B), emit a turnover
        at that frame. Gaps (-1) are ignored; team is resolved with short lookback.
        """
        def resolve_team(frame_idx, holder_id):
            if holder_id == -1:
                return -1
            if 0 <= frame_idx < len(player_assignment):
                t = player_assignment[frame_idx].get(holder_id, -1)
                if t != -1:
                    return t
            start = max(0, frame_idx - max_lookback_frames)
            for f in range(frame_idx - 1, start - 1, -1):
                t = player_assignment[f].get(holder_id, -1)
                if t != -1:
                    return t
            return -1

        turnovers = []
        prev_holder = -1
        prev_team = -1
        for f, holder in enumerate(ball_acquisition):
            team = resolve_team(f, holder)
            if holder != -1 and team != -1 and prev_holder != -1 and prev_team != -1:
                if holder != prev_holder and team != prev_team:
                    turnovers.append({'team': prev_team, 'player': prev_holder, 'frame': f, 'type': 'turnover'})
            if holder != -1 and team != -1:
                prev_holder = holder
                prev_team = team
        return turnovers

    def derive_turnovers_from_interceptions(self, ball_acquisition, player_assignment, interceptions):
        """
        Force-create turnover events from interceptions list.

        Args:
            ball_acquisition (list[int]): holder id per frame (-1 if none)
            player_assignment (list[dict]): frame -> {player_id: team_id}
            interceptions (list[int]): frame -> team id that intercepted (-1 if none)

        Returns:
            list[dict]: turnover events [{team, player, frame, type}]
        """
        turnovers = []
        prev_holder = -1
        prev_team = -1

        def resolve_team(frame_idx, holder_id):
            if holder_id == -1:
                return -1
            if 0 <= frame_idx < len(player_assignment):
                team = player_assignment[frame_idx].get(holder_id, -1)
                if team != -1:
                    return team
            # look back a few frames
            start = max(0, frame_idx - 8)
            for f in range(frame_idx - 1, start - 1, -1):
                team = player_assignment[f].get(holder_id, -1)
                if team != -1:
                    return team
            return -1

        for frame in range(len(ball_acquisition)):
            holder = ball_acquisition[frame]
            if holder != -1:
                team = resolve_team(frame, holder)
            else:
                team = -1

            if interceptions and frame < len(interceptions) and interceptions[frame] != -1:
                # interception means possession switched to other team at this frame
                # credit turnover to previous valid holder/team
                if prev_holder != -1 and prev_team != -1:
                    turnovers.append({
                        'team': prev_team,
                        'player': prev_holder,
                        'frame': frame,
                        'type': 'turnover'
                    })

            if holder != -1:
                prev_holder = holder
                prev_team = team

        return turnovers
