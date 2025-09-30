# Advanced Basketball Shot Detection using YOLOv8
# Based on AI-Basketball-Shot-Detection-Tracker repository
# Adapted for integration with existing basketball analysis pipeline

import math
import numpy as np
import torch
import pickle
import os
from ultralytics import YOLO
import cv2
import cvzone
from typing import List, Tuple, Dict, Optional


class AdvancedShotDetector:
    """
    Advanced shot detection using YOLOv8 model trained specifically for basketball and hoop detection.
    Uses trajectory analysis and motion cleaning for high accuracy shot detection.
    """
    
    def __init__(self, model_path: str = "models/yolov8_basketball_detector.pt"):
        """
        Initialize the advanced shot detector with YOLOv8 model.
        
        Args:
            model_path: Path to the trained YOLOv8 model file
        """
        self.model_path = model_path
        self.model = None
        self.device = self._get_device()
        self.class_names = ['Basketball', 'Basketball Hoop']
        
        # Shot detection state
        self.ball_positions = []  # List of ((x, y), frame, width, height, confidence)
        self.hoop_positions = []  # List of ((x, y), frame, width, height, confidence)
        
        # Shot tracking state
        self.shots_detected = []
        self.current_shot_state = {
            'up': False,
            'down': False,
            'up_frame': 0,
            'down_frame': 0
        }
        
        # Detection parameters
        self.ball_confidence_threshold = 0.3
        self.hoop_confidence_threshold = 0.5
        self.near_hoop_confidence_threshold = 0.15
        
        self._load_model()
    
    def _get_device(self) -> str:
        """Automatically select the best available device (CUDA, MPS, or CPU)."""
        if torch.cuda.is_available():
            return 'cuda'
        elif torch.backends.mps.is_available():
            return 'mps'
        else:
            return 'cpu'
    
    def _load_model(self):
        """Load the YOLOv8 model."""
        try:
            self.model = YOLO(self.model_path)
            print(f"✅ Loaded YOLOv8 model from {self.model_path} on {self.device}")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
    
    def detect_shots_with_caching(self, video_path: str, ball_tracks: List, 
                                 player_tracks: List, team_assignments: Dict) -> List[Dict]:
        """
        Detect shots in video with caching support and player identification.
        
        Args:
            video_path: Path to the input video
            ball_tracks: List of ball tracking data
            player_tracks: List of player tracking data  
            team_assignments: Dictionary of player team assignments
            
        Returns:
            List of detected shots with metadata including shooter identification
        """
        cache_file = f"stubs/advanced_shot_detection_{os.path.basename(video_path)}.pkl"
        
        # Check cache first
        if os.path.exists(cache_file):
            print("📁 Loading advanced shot detection from cache...")
            try:
                with open(cache_file, 'rb') as f:
                    shots = pickle.load(f)
                # Still need to identify shooters even with cached shots
                shots = self._identify_shooters(shots, ball_tracks, player_tracks, team_assignments)
                return shots
            except Exception as e:
                print(f"⚠️ Cache load failed: {e}, proceeding with detection...")
        
        print("🔍 Running advanced shot detection with YOLOv8...")
        shots_data = self._detect_shots_from_video(video_path)
        
        # Identify shooters using player tracking data
        shots_data = self._identify_shooters(shots_data, ball_tracks, player_tracks, team_assignments)
        
        # Cache results
        try:
            os.makedirs(os.path.dirname(cache_file), exist_ok=True)
            with open(cache_file, 'wb') as f:
                pickle.dump(shots_data, f)
            print(f"💾 Cached advanced shot detection to {cache_file}")
        except Exception as e:
            print(f"⚠️ Cache save failed: {e}")
        
        return shots_data
    
    def _identify_shooters(self, shots_data: Dict, ball_tracks: List, 
                          player_tracks: List, team_assignments: Dict) -> Dict:
        """
        Identify which player took each shot by finding the closest player to the ball.
        
        Args:
            shots_data: Dictionary containing formatted shot data
            ball_tracks: List of ball tracking data
            player_tracks: List of player tracking data
            team_assignments: Dictionary of player team assignments
            
        Returns:
            Dictionary of shots with shooter identification added
        """
        if not shots_data or not shots_data.get('all_shots'):
            return shots_data
            
        shots = shots_data['all_shots']
        print(f"🎯 Identifying shooters for {len(shots)} detected shots...")
        
        for shot in shots:
            shot_frame = shot.get('frame', 0)
            shot_location = shot.get('location', (0, 0))
            
            # Find the closest player to the ball at the shot frame
            shooter_id = self._find_closest_player_to_ball(
                shot_frame, shot_location, player_tracks, ball_tracks
            )
            
            # Update shot data with shooter information
            shot['shooter_id'] = shooter_id
            shot['team'] = self._get_player_team(shooter_id, team_assignments, shot_frame)
            
            print(f"🎯 Shot at frame {shot_frame}: Shooter ID {shooter_id}, Team {shot['team']}")
        
        # Update the formatted data structure with shooter information
        self._update_formatted_shots_with_shooters(shots_data)
        
        return shots_data
    
    def _update_formatted_shots_with_shooters(self, shots_data: Dict):
        """
        Update the formatted shots data structure with shooter information.
        
        Args:
            shots_data: Dictionary containing formatted shot data
        """
        # Clear existing by_player and by_team data
        shots_data['by_player'] = {}
        shots_data['by_team'] = {}
        
        # Rebuild the data structure with shooter information
        for shot in shots_data['all_shots']:
            shooter_id = shot.get('shooter_id', 'Unknown')
            team_id = shot.get('team', 1)
            
            # Update by_player data
            if shooter_id not in shots_data['by_player']:
                shots_data['by_player'][shooter_id] = {
                    'shots': [],
                    'team': team_id,
                    'made': 0,
                    'missed': 0
                }
            shots_data['by_player'][shooter_id]['shots'].append(shot)
            
            # Count made/missed shots
            if shot['outcome'] == 'made':
                shots_data['by_player'][shooter_id]['made'] += 1
            else:
                shots_data['by_player'][shooter_id]['missed'] += 1
        
        # Update by_team data - shot chart generator expects direct list of shots
        for player_id, player_data in shots_data['by_player'].items():
            team_id = player_data['team']
            if team_id not in shots_data['by_team']:
                shots_data['by_team'][team_id] = []  # Direct list of shots, not nested structure
            
            # Add all shots from this player to the team
            shots_data['by_team'][team_id].extend(player_data['shots'])
        
        # Ensure both teams exist (shot chart generator expects this)
        if 1 not in shots_data['by_team']:
            shots_data['by_team'][1] = []
        if 2 not in shots_data['by_team']:
            shots_data['by_team'][2] = []
    
    def _find_closest_player_to_ball(self, shot_frame: int, shot_location: tuple, 
                                   player_tracks: List, ball_tracks: List) -> str:
        """
        Find the closest player to the ball at the shot frame.
        
        Args:
            shot_frame: Frame number where shot occurred
            shot_location: (x, y) coordinates of the shot
            player_tracks: List of player tracking data [frame][player_id] = {"bbox": [x1, y1, x2, y2]}
            ball_tracks: List of ball tracking data [frame][ball_id] = {"bbox": [x1, y1, x2, y2]}
            
        Returns:
            Player ID of the closest player, or 'Unknown' if not found
        """
        min_distance = float('inf')
        closest_player = 'Unknown'
        
        # Look for players around the shot frame (±5 frames for tolerance)
        frame_range = range(max(0, shot_frame - 5), shot_frame + 6)
        
        for frame in frame_range:
            if frame >= len(player_tracks) or frame >= len(ball_tracks):
                continue
                
            # Get ball position for this frame
            ball_frame_data = ball_tracks[frame] if frame < len(ball_tracks) else {}
            if not ball_frame_data:
                continue
                
            ball_center = None
            # Look for ball ID 1 (as per the tracker implementation)
            if 1 in ball_frame_data and 'bbox' in ball_frame_data[1]:
                bbox = ball_frame_data[1]['bbox']
                ball_center = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
            
            if not ball_center:
                continue
            
            # Get player positions for this frame
            player_frame_data = player_tracks[frame] if frame < len(player_tracks) else {}
            if not player_frame_data:
                continue
                
            for player_id, player_info in player_frame_data.items():
                if 'bbox' in player_info:
                    bbox = player_info['bbox']
                    player_center = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
                    
                    # Calculate distance between player and ball
                    distance = ((player_center[0] - ball_center[0]) ** 2 + 
                              (player_center[1] - ball_center[1]) ** 2) ** 0.5
                    
                    if distance < min_distance:
                        min_distance = distance
                        closest_player = str(player_id)  # Convert to string for consistency
        
        # If we found a player within a reasonable distance (e.g., 150 pixels)
        if min_distance < 150:
            return closest_player
        else:
            return 'Unknown'
    
    def _get_player_team(self, player_id: str, team_assignments: Dict, frame: int) -> int:
        """
        Get the team assignment for a player at a specific frame.
        
        Args:
            player_id: Player ID to look up
            team_assignments: Dictionary of player team assignments
            frame: Frame number
            
        Returns:
            Team number (1 or 2), defaulting to 1 if not found
        """
        if not team_assignments or frame >= len(team_assignments):
            return 1
            
        frame_assignments = team_assignments[frame]
        return frame_assignments.get(player_id, 1)
    
    def _detect_shots_from_video(self, video_path: str) -> List[Dict]:
        """
        Detect shots by processing the video frame by frame.
        
        Args:
            video_path: Path to the input video
            
        Returns:
            List of detected shots
        """
        cap = cv2.VideoCapture(video_path)
        frame_count = 0
        shots = []
        
        # Reset state for new video
        self.ball_positions = []
        self.hoop_positions = []
        self.current_shot_state = {'up': False, 'down': False, 'up_frame': 0, 'down_frame': 0}
        
        print(f"🎥 Processing video: {video_path}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Run YOLOv8 detection
            results = self.model(frame, stream=True, device=self.device)
            
            # Process detections
            for r in results:
                boxes = r.boxes
                if boxes is not None:
                    for box in boxes:
                        self._process_detection(box, frame_count)
            
            # Clean motion data
            self._clean_motion_data(frame_count)
            
            # Detect shots
            shot_detected = self._detect_shot_attempt(frame_count)
            if shot_detected:
                shots.append(shot_detected)
            
            frame_count += 1
            
            # Progress update
            if frame_count % 100 == 0:
                print(f"   Processed {frame_count} frames, detected {len(shots)} shots")
        
        cap.release()
        print(f"✅ Advanced shot detection complete: {len(shots)} shots detected")
        
        # Format shots for compatibility with existing shot chart generator
        formatted_shots = {
            'all_shots': shots,
            'by_player': {},
            'by_team': {},
            'by_zone': {}
        }
        
        # Group shots by player (will be updated after shooter identification)
        for shot in shots:
            shooter_id = shot.get('shooter_id', 'Unknown')
            team_id = shot.get('team', 1)
            if shooter_id not in formatted_shots['by_player']:
                formatted_shots['by_player'][shooter_id] = {
                    'shots': [],
                    'team': team_id,
                    'made': 0,
                    'missed': 0
                }
            formatted_shots['by_player'][shooter_id]['shots'].append(shot)
            
            # Count made/missed shots
            if shot['outcome'] == 'made':
                formatted_shots['by_player'][shooter_id]['made'] += 1
            else:
                formatted_shots['by_player'][shooter_id]['missed'] += 1
        
        # Populate by_team data
        for player_id, player_data in formatted_shots['by_player'].items():
            team_id = player_data['team']
            if team_id not in formatted_shots['by_team']:
                formatted_shots['by_team'][team_id] = {
                    'shots': [],
                    'made': 0,
                    'missed': 0
                }
            formatted_shots['by_team'][team_id]['shots'].extend(player_data['shots'])
        
        # Ensure both teams exist (even if empty)
        for team_id in [1, 2]:
            if team_id not in formatted_shots['by_team']:
                formatted_shots['by_team'][team_id] = {
                    'shots': [],
                    'made': 0,
                    'missed': 0
                }
        
        # Convert team data to just shots list for compatibility
        for team_id in formatted_shots['by_team']:
            formatted_shots['by_team'][team_id] = formatted_shots['by_team'][team_id]['shots']
        
        return formatted_shots
    
    def _process_detection(self, box, frame_count: int):
        """
        Process individual YOLOv8 detection box.
        
        Args:
            box: YOLOv8 detection box
            frame_count: Current frame number
        """
        # Extract box information
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        w, h = x2 - x1, y2 - y1
        
        # Confidence and class
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        current_class = self.class_names[cls]
        
        center = (int(x1 + w / 2), int(y1 + h / 2))
        
        # Process basketball detections
        if current_class == "Basketball":
            # Use higher confidence threshold or lower if near hoop
            if (conf > self.ball_confidence_threshold or 
                (self._in_hoop_region(center) and conf > self.near_hoop_confidence_threshold)):
                self.ball_positions.append((center, frame_count, w, h, conf))
        
        # Process basketball hoop detections
        elif current_class == "Basketball Hoop":
            if conf > self.hoop_confidence_threshold:
                self.hoop_positions.append((center, frame_count, w, h, conf))
    
    def _in_hoop_region(self, center: Tuple[int, int]) -> bool:
        """
        Check if a point is near the hoop region.
        
        Args:
            center: (x, y) coordinates to check
            
        Returns:
            True if point is near hoop, False otherwise
        """
        if len(self.hoop_positions) < 1:
            return False
        
        x, y = center
        hoop_center = self.hoop_positions[-1][0]
        hoop_w = self.hoop_positions[-1][2]
        hoop_h = self.hoop_positions[-1][3]
        
        # Define region around hoop
        x1 = hoop_center[0] - 1 * hoop_w
        x2 = hoop_center[0] + 1 * hoop_w
        y1 = hoop_center[1] - 1 * hoop_h
        y2 = hoop_center[1] + 0.5 * hoop_h
        
        return x1 < x < x2 and y1 < y < y2
    
    def _clean_motion_data(self, frame_count: int):
        """
        Clean ball and hoop position data to remove inaccurate detections.
        
        Args:
            frame_count: Current frame number
        """
        # Clean ball positions
        self.ball_positions = self._clean_ball_positions(frame_count)
        
        # Clean hoop positions
        if len(self.hoop_positions) > 1:
            self.hoop_positions = self._clean_hoop_positions()
    
    def _clean_ball_positions(self, frame_count: int) -> List:
        """
        Remove inaccurate ball detections based on motion and size constraints.
        
        Args:
            frame_count: Current frame number
            
        Returns:
            Cleaned list of ball positions
        """
        if len(self.ball_positions) > 1:
            # Get last two positions
            prev_pos = self.ball_positions[-2]
            curr_pos = self.ball_positions[-1]
            
            # Calculate distance and frame difference
            prev_center = prev_pos[0]
            curr_center = curr_pos[0]
            dist = math.sqrt((curr_center[0] - prev_center[0])**2 + (curr_center[1] - prev_center[1])**2)
            
            prev_w, prev_h = prev_pos[2], prev_pos[3]
            curr_w, curr_h = curr_pos[2], curr_pos[3]
            frame_diff = curr_pos[1] - prev_pos[1]
            
            # Maximum allowed movement (4x ball diameter within 5 frames)
            max_dist = 4 * math.sqrt(prev_w**2 + prev_h**2)
            
            # Remove if ball moved too far too fast
            if dist > max_dist and frame_diff < 5:
                self.ball_positions.pop()
            
            # Remove if ball is not relatively square (aspect ratio check)
            elif (curr_w * 1.4 < curr_h) or (curr_h * 1.4 < curr_w):
                self.ball_positions.pop()
        
        # Remove old positions (older than 30 frames)
        while len(self.ball_positions) > 0 and frame_count - self.ball_positions[0][1] > 30:
            self.ball_positions.pop(0)
        
        return self.ball_positions
    
    def _clean_hoop_positions(self) -> List:
        """
        Remove inaccurate hoop detections based on motion constraints.
        
        Returns:
            Cleaned list of hoop positions
        """
        if len(self.hoop_positions) > 1:
            # Get last two positions
            prev_pos = self.hoop_positions[-2]
            curr_pos = self.hoop_positions[-1]
            
            # Calculate distance and frame difference
            prev_center = prev_pos[0]
            curr_center = curr_pos[0]
            dist = math.sqrt((curr_center[0] - prev_center[0])**2 + (curr_center[1] - prev_center[1])**2)
            
            prev_w, prev_h = prev_pos[2], prev_pos[3]
            curr_w, curr_h = curr_pos[2], curr_pos[3]
            frame_diff = curr_pos[1] - prev_pos[1]
            
            # Maximum allowed movement (0.5x hoop diameter within 5 frames)
            max_dist = 0.5 * math.sqrt(prev_w**2 + prev_h**2)
            
            # Remove if hoop moved too far too fast
            if dist > max_dist and frame_diff < 5:
                self.hoop_positions.pop()
            
            # Remove if hoop is not relatively square
            elif (curr_w * 1.3 < curr_h) or (curr_h * 1.3 < curr_w):
                self.hoop_positions.pop()
        
        # Keep only last 25 hoop positions
        while len(self.hoop_positions) > 25:
            self.hoop_positions.pop(0)
        
        return self.hoop_positions
    
    def _detect_shot_attempt(self, frame_count: int) -> Optional[Dict]:
        """
        Detect if a shot attempt occurred based on ball trajectory.
        Improved timing to wait for complete shot sequence.
        
        Args:
            frame_count: Current frame number
            
        Returns:
            Shot data if shot detected, None otherwise
        """
        if len(self.hoop_positions) == 0 or len(self.ball_positions) == 0:
            return None
        
        # Detect when ball is in 'up' region (near backboard)
        if not self.current_shot_state['up']:
            if self._detect_up():
                self.current_shot_state['up'] = True
                self.current_shot_state['up_frame'] = self.ball_positions[-1][1]
                # print(f"🔍 Ball detected in UP region at frame {frame_count} (time: {frame_count/24:.1f}s)")
        
        # Detect when ball is in 'down' region (below hoop)
        if self.current_shot_state['up'] and not self.current_shot_state['down']:
            if self._detect_down():
                self.current_shot_state['down'] = True
                self.current_shot_state['down_frame'] = self.ball_positions[-1][1]
                # print(f"🔍 Ball detected in DOWN region at frame {frame_count} (time: {frame_count/24:.1f}s)")
        
        # Check for shot completion (ball goes from up to down)
        if (self.current_shot_state['up'] and self.current_shot_state['down'] and 
            self.current_shot_state['up_frame'] < self.current_shot_state['down_frame']):
            
            # IMPROVED: Add delay to ensure shot sequence is complete
            # Wait for ball to be consistently below hoop for several frames
            frames_since_down = frame_count - self.current_shot_state['down_frame']
            
            # Only detect shot after ball has been down for at least 15 frames (0.6 seconds at 24fps)
            # and ensure we have enough ball trajectory data
            # print(f"🔍 Checking shot conditions: frames_since_down={frames_since_down}, ball_positions={len(self.ball_positions)}")
            if (frames_since_down >= 15 and 
                len(self.ball_positions) >= 5 and  # Need sufficient trajectory data
                self._validate_shot_sequence()):  # Additional validation
                
                # Determine if shot was made
                shot_made = self._score_shot()
                
                # Create shot data - use down_frame as the actual shot completion time
                video_ball_position = self.ball_positions[-1][0]  # Last ball position in video coordinates
                
                # Convert video coordinates to NCAA court coordinates
                # Video dimensions: 640x360, NCAA court dimensions: 94x50 feet
                ncaa_x = video_ball_position[0] * 94 / 640
                ncaa_y = video_ball_position[1] * 50 / 360
                shot_location = (ncaa_x, ncaa_y)
                
                # Classify shot type and zone based on tactical coordinates
                shot_type, shot_zone = self._classify_shot_type(shot_location)
                
                shot_data = {
                    'shooter_id': None,  # Would need player tracking integration
                    'frame': self.current_shot_state['down_frame'],  # Use down_frame as shot time
                    'location': shot_location,  # Now in tactical coordinates
                    'outcome': 'made' if shot_made else 'missed',
                    'ball_position': video_ball_position,  # Keep original video coordinates
                    'shot_type': shot_type,
                    'shot_zone': shot_zone,
                    'confidence': self._calculate_shot_confidence()
                }
                
                print(f"🎯 Shot detected at frame {self.current_shot_state['down_frame']} - {'MADE' if shot_made else 'MISSED'}")
                
                # Reset shot state
                self.current_shot_state = {'up': False, 'down': False, 'up_frame': 0, 'down_frame': 0}
                
                return shot_data
        
        # IMPROVED: Reset shot state if too much time has passed without completion
        if (self.current_shot_state['up'] and 
            frame_count - self.current_shot_state['up_frame'] > 150):  # Reset after 6+ seconds
            print(f"🔄 Resetting shot state - too much time passed since up detection")
            self.current_shot_state = {'up': False, 'down': False, 'up_frame': 0, 'down_frame': 0}
        
        return None
    
    def _validate_shot_sequence(self) -> bool:
        """
        Validate that the detected sequence represents a real shot attempt.
        
        Returns:
            True if sequence looks like a valid shot, False otherwise
        """
        if len(self.ball_positions) < 5:  # More lenient
            print(f"❌ Validation failed: Not enough ball positions ({len(self.ball_positions)})")
            return False
        
        # Check if ball actually moved from up to down regions
        up_frame = self.current_shot_state['up_frame']
        down_frame = self.current_shot_state['down_frame']
        
        # Ensure we have enough frames between up and down detection
        if down_frame - up_frame < 5:  # At least 0.2 seconds between up and down
            print(f"❌ Validation failed: Not enough time between up and down ({down_frame - up_frame} frames)")
            return False
        
        # Check if ball was consistently in down region after detection
        # Look at recent ball positions to ensure they're actually below the hoop
        if len(self.hoop_positions) == 0:
            print("❌ Validation failed: No hoop positions")
            return False
            
        hoop_center = self.hoop_positions[-1][0]
        hoop_h = self.hoop_positions[-1][3]
        threshold_y = hoop_center[1] + 0.5 * hoop_h
        
        recent_positions = self.ball_positions[-3:]  # Last 3 positions (more lenient)
        below_hoop_count = 0
        for pos, frame, w, h, conf in recent_positions:
            if pos[1] > threshold_y:  # If position is below hoop
                below_hoop_count += 1
        
        # print(f"🔍 Validation: {below_hoop_count}/3 positions below hoop (threshold_y={threshold_y})")
        # Require at least 2 out of 3 recent positions to be below hoop
        return below_hoop_count >= 2
    
    def _classify_shot_type(self, shot_location: Tuple[float, float]) -> Tuple[str, str]:
        """
        Classify shot type and zone based on NCAA court coordinates.
        
        Args:
            shot_location: (x, y) coordinates in NCAA court (94x50 feet)
            
        Returns:
            Tuple of (shot_type, shot_zone)
        """
        x, y = shot_location
        
        # NCAA Court dimensions (94 x 50 feet)
        court_width = 94
        court_height = 50
        
        # Basket positions (4.25 ft from baseline)
        left_basket_x = 5.25
        right_basket_x = 88.75
        basket_y = 25  # Center of court
        
        # Paint area (12 ft wide, 18 ft long)
        paint_width = 12
        paint_length = 18
        left_paint_x1 = 0
        left_paint_x2 = paint_length  # 18
        right_paint_x1 = court_width - paint_length  # 76
        right_paint_x2 = court_width  # 94
        paint_y1 = basket_y - paint_width/2  # 19
        paint_y2 = basket_y + paint_width/2  # 31
        
        # Three-point line (22.15 ft radius)
        three_point_radius = 22.15
        
        # Determine which basket the shot is targeting (closer basket)
        left_distance = ((x - left_basket_x)**2 + (y - basket_y)**2)**0.5
        right_distance = ((x - right_basket_x)**2 + (y - basket_y)**2)**0.5
        
        if left_distance < right_distance:
            # Shooting at left basket
            target_basket_x = left_basket_x
            paint_x1, paint_x2 = left_paint_x1, left_paint_x2
        else:
            # Shooting at right basket
            target_basket_x = right_basket_x
            paint_x1, paint_x2 = right_paint_x1, right_paint_x2
        
        # Paint area
        if paint_x1 <= x <= paint_x2 and paint_y1 <= y <= paint_y2:
            return 'Paint Shot', 'Paint'
        
        # Three-point areas
        distance_from_basket = ((x - target_basket_x)**2 + (y - basket_y)**2)**0.5
        if distance_from_basket > three_point_radius:
            if x < court_width / 2:  # Left side of court
                return '3-Pointer', 'Left 3-Point'
            else:  # Right side of court
                return '3-Pointer', 'Right 3-Point'
        
        # Mid-range areas
        if paint_x1 <= x <= paint_x2 and paint_y1 <= y <= paint_y2:
            return 'Paint Shot', 'Paint'
        elif x < court_width / 2:  # Left side
            return 'Mid-Range', 'Left Mid-Range'
        else:  # Right side
            return 'Mid-Range', 'Right Mid-Range'
    
    def _detect_up(self) -> bool:
        """
        Detect if ball is in the 'up' region (near backboard).
        
        Returns:
            True if ball is in up region
        """
        if len(self.hoop_positions) == 0 or len(self.ball_positions) == 0:
            return False
        
        hoop_center = self.hoop_positions[-1][0]
        hoop_w = self.hoop_positions[-1][2]
        hoop_h = self.hoop_positions[-1][3]
        ball_center = self.ball_positions[-1][0]
        
        # Define up region (around backboard)
        x1 = hoop_center[0] - 4 * hoop_w
        x2 = hoop_center[0] + 4 * hoop_w
        y1 = hoop_center[1] - 2 * hoop_h
        y2 = hoop_center[1] - 0.5 * hoop_h
        
        return (x1 < ball_center[0] < x2 and y1 < ball_center[1] < y2)
    
    def _detect_down(self) -> bool:
        """
        Detect if ball is in the 'down' region (below hoop).
        
        Returns:
            True if ball is below hoop
        """
        if len(self.hoop_positions) == 0 or len(self.ball_positions) == 0:
            return False
        
        hoop_center = self.hoop_positions[-1][0]
        hoop_h = self.hoop_positions[-1][3]
        ball_center = self.ball_positions[-1][0]
        
        # Ball is below the hoop
        threshold_y = hoop_center[1] + 0.5 * hoop_h
        return ball_center[1] > threshold_y
    
    def _score_shot(self) -> bool:
        """
        Determine if a shot was made using trajectory analysis.
        
        Returns:
            True if shot was made, False otherwise
        """
        if len(self.hoop_positions) == 0 or len(self.ball_positions) == 0:
            return False
        
        hoop_center = self.hoop_positions[-1][0]
        hoop_w = self.hoop_positions[-1][2]
        hoop_h = self.hoop_positions[-1][3]
        rim_height = hoop_center[1] - 0.5 * hoop_h
        
        # Find ball positions above and below rim
        x_coords = []
        y_coords = []
        
        for i in reversed(range(len(self.ball_positions))):
            ball_pos = self.ball_positions[i]
            if ball_pos[0][1] < rim_height:
                x_coords.append(ball_pos[0][0])
                y_coords.append(ball_pos[0][1])
                # Add next point if available
                if i + 1 < len(self.ball_positions):
                    next_pos = self.ball_positions[i + 1]
                    x_coords.append(next_pos[0][0])
                    y_coords.append(next_pos[0][1])
                break
        
        # Use linear regression to predict trajectory
        if len(x_coords) > 1:
            try:
                m, b = np.polyfit(x_coords, y_coords, 1)
                predicted_x = (rim_height - b) / m
                
                # Check if trajectory crosses hoop
                rim_x1 = hoop_center[0] - 0.4 * hoop_w
                rim_x2 = hoop_center[0] + 0.4 * hoop_w
                
                # Include rebound zone
                rebound_zone = 10
                if (rim_x1 - rebound_zone < predicted_x < rim_x2 + rebound_zone):
                    return True
            except:
                pass
        
        return False
    
    def _calculate_shot_confidence(self) -> float:
        """
        Calculate confidence score for the detected shot.
        
        Returns:
            Confidence score between 0 and 1
        """
        if len(self.ball_positions) == 0 or len(self.hoop_positions) == 0:
            return 0.0
        
        # Base confidence on detection quality
        ball_conf = self.ball_positions[-1][4] if self.ball_positions else 0.0
        hoop_conf = self.hoop_positions[-1][4] if self.hoop_positions else 0.0
        
        # Average confidence with slight weighting toward ball detection
        return (ball_conf * 0.6 + hoop_conf * 0.4)
