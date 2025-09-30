import cv2
import numpy as np

class PossessionAndTurnoverDrawer:
    """
    Draws possession and turnover information on video frames.
    """
    
    def __init__(self):
        """Initialize the drawer with default styling."""
        self.possession_color = (0, 255, 0)  # Green for possessions
        self.turnover_color = (0, 0, 255)    # Red for turnovers
        self.text_color = (255, 255, 255)    # White text
        self.bg_color = (0, 0, 0)            # Black background
        
    def draw_possession_info(self, frame, possession_stats, frame_num):
        """
        Draw possession statistics on the frame.
        
        Args:
            frame (numpy.ndarray): Video frame to draw on
            possession_stats (dict): Possession statistics
            frame_num (int): Current frame number
            
        Returns:
            numpy.ndarray: Frame with possession info drawn
        """
        height, width = frame.shape[:2]
        
        # Create semi-transparent overlay
        overlay = frame.copy()
        
        # Draw background rectangle for stats
        cv2.rectangle(overlay, (10, 10), (400, 200), self.bg_color, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Draw team 1 stats
        team1_text = f"Team 1: {possession_stats['team_1']['possessions']} poss, {possession_stats['team_1']['turnovers']} to"
        cv2.putText(frame, team1_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.text_color, 2)
        
        # Draw team 2 stats  
        team2_text = f"Team 2: {possession_stats['team_2']['possessions']} poss, {possession_stats['team_2']['turnovers']} to"
        cv2.putText(frame, team2_text, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.text_color, 2)
        
        # Draw current frame info
        frame_text = f"Frame: {frame_num}"
        cv2.putText(frame, frame_text, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.text_color, 1)
        
        return frame
    
    def draw_possession_events(self, frame, possessions, turnovers, frame_num):
        """
        Draw possession and turnover events on the frame.
        
        Args:
            frame (numpy.ndarray): Video frame to draw on
            possessions (list): List of possession events
            turnovers (list): List of turnover events
            frame_num (int): Current frame number
            
        Returns:
            numpy.ndarray: Frame with events drawn
        """
        height, width = frame.shape[:2]
        
        # Check for possessions in current frame
        for possession in possessions:
            if possession['start_frame'] <= frame_num <= possession['end_frame']:
                # Draw possession indicator
                cv2.circle(frame, (width - 50, 50), 15, self.possession_color, -1)
                cv2.putText(frame, "POSS", (width - 80, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.text_color, 1)
                break
        
        # Check for turnovers in current frame
        for turnover in turnovers:
            if turnover['frame'] == frame_num:
                # Draw turnover indicator
                cv2.circle(frame, (width - 50, 80), 15, self.turnover_color, -1)
                cv2.putText(frame, "TO", (width - 70, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.text_color, 1)
                break
        
        return frame
    
    def draw_player_possession_stats(self, frame, possession_stats, frame_num):
        """
        Draw individual player possession statistics.
        
        Args:
            frame (numpy.ndarray): Video frame to draw on
            possession_stats (dict): Possession statistics including player data
            frame_num (int): Current frame number
            
        Returns:
            numpy.ndarray: Frame with player stats drawn
        """
        height, width = frame.shape[:2]
        
        # Draw player stats on the right side
        y_offset = 120
        cv2.putText(frame, "Top Players:", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.text_color, 1)
        
        # Show top 3 players by possession time
        player_list = []
        for player_id, stats in possession_stats['players'].items():
            player_list.append((player_id, stats['total_time'], stats['possessions'], stats['turnovers']))
        
        player_list.sort(key=lambda x: x[1], reverse=True)  # Sort by total time
        
        for i, (player_id, total_time, possessions, turnovers) in enumerate(player_list[:3]):
            y_offset += 25
            player_text = f"P{player_id}: {possessions}poss, {turnovers}to"
            cv2.putText(frame, player_text, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.text_color, 1)
        
        return frame
    
    def draw(self, video_frames, possessions, turnovers, possession_stats):
        """
        Main drawing function that processes all frames.
        
        Args:
            video_frames (list): List of video frames
            possessions (list): List of possession events
            turnovers (list): List of turnover events
            possession_stats (dict): Possession statistics
            
        Returns:
            list: List of frames with possession and turnover info drawn
        """
        output_frames = []
        
        for frame_num, frame in enumerate(video_frames):
            # Draw possession statistics
            frame = self.draw_possession_info(frame, possession_stats, frame_num)
            
            # Draw possession events
            frame = self.draw_possession_events(frame, possessions, turnovers, frame_num)
            
            # Draw player stats
            frame = self.draw_player_possession_stats(frame, possession_stats, frame_num)
            
            output_frames.append(frame)
        
        return output_frames
