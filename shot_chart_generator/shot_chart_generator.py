import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Rectangle, Circle, Arc
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import fftconvolve
from scipy.ndimage import gaussian_filter
import seaborn as sns
sys.path.append('../')
from utils import read_stub, save_stub

class ShotChartGenerator:
    """
    A class that generates shot chart visualizations and heatmaps for basketball analysis.

    HOW IT WORKS:
    ============
    1. Creates individual shot charts for each player showing shot locations and outcomes
    2. Generates team-wide shot charts with heatmap overlays
    3. Produces overall game shot chart with all shots
    4. Uses tactical view coordinates to map shots to court positions
    5. Creates both static images and interactive visualizations

    VISUALIZATION FEATURES:
    =======================
    - Individual player shot charts with made/missed indicators
    - Team shot charts with shooting percentage by zone
    - Heatmap overlays showing shot frequency and accuracy
    - Court overlay with proper basketball court markings
    - Statistical summaries and shooting percentages

    TECHNICAL DETAILS:
    ==================
    - Uses matplotlib and seaborn for visualization
    - Supports both 2D and 3D shot chart representations
    - Generates high-resolution images suitable for analysis
    - Integrates with existing tactical view coordinate system
    - Provides customizable styling and color schemes
    """

    def __init__(self, court_width=94, court_height=50):
        """
        Initialize the ShotChartGenerator with NCAA court dimensions.

        Args:
            court_width (int): Width of the NCAA court in feet (94 ft)
            court_height (int): Height of the NCAA court in feet (50 ft)
        """
        self.court_width = court_width
        self.court_height = court_height
        
        # Define court zones for analysis
        self.court_zones = self._define_court_zones()
        
        # Set up color schemes
        self.made_color = '#00FF00'      # Green for made shots
        self.missed_color = '#FF0000'    # Red for missed shots
        self.heatmap_colors = ['#FFFFFF', '#FFFF00', '#FFA500', '#FF0000']  # White to red
    
    def draw_ncaa_court(self, ax=None, court_color='#F5F5DC', line_color='black', lw=2):
        """
        Draw a full NCAA basketball court (94x50 ft).
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(14, 7))
        
        # Court dimensions
        court_length = 94
        court_width = 50
        
        # Hoop locations
        left_hoop = (5.25, 25)
        right_hoop = (court_length - 5.25, 25)
        
        # 3-point radius
        three_pt_radius = 22.15
        corner_dist = 22  # NCAA has straight lines in corners
        
        # Outer boundary
        ax.add_patch(Rectangle((0,0), court_length, court_width,
                               linewidth=lw, edgecolor=line_color, facecolor=court_color))
        
        # Center circle + midcourt line
        ax.add_patch(Circle((court_length/2, court_width/2), 6, lw=lw, fill=False, edgecolor=line_color))
        ax.plot([court_length/2, court_length/2], [0, court_width], color=line_color, lw=lw)
        
        # Hoops
        ax.add_patch(Circle(left_hoop, 0.75, lw=lw, fill=False, edgecolor=line_color))
        ax.add_patch(Circle(right_hoop, 0.75, lw=lw, fill=False, edgecolor=line_color))
        
        # Backboards
        ax.plot([4,4], [22,28], color=line_color, lw=lw)
        ax.plot([90,90], [22,28], color=line_color, lw=lw)
        
        # Paint rectangles
        ax.add_patch(Rectangle((0,19), 18, 12, lw=lw, fill=False, edgecolor=line_color))
        ax.add_patch(Rectangle((court_length-18,19), 18, 12, lw=lw, fill=False, edgecolor=line_color))
        
        # Free throw arcs
        ax.add_patch(Arc((18,25), 12,12, theta1=270, theta2=90, lw=lw, fill=False, edgecolor=line_color))
        ax.add_patch(Arc((court_length-18,25), 12,12, theta1=90, theta2=270, lw=lw, fill=False, edgecolor=line_color))
        
        # 3-point arcs
        ax.add_patch(Arc(left_hoop, 2*three_pt_radius, 2*three_pt_radius,
                         theta1=-68, theta2=68, lw=lw, fill=False, edgecolor=line_color))
        ax.add_patch(Arc(right_hoop, 2*three_pt_radius, 2*three_pt_radius,
                         theta1=112, theta2=248, lw=lw, fill=False, edgecolor=line_color))
        
        # Corner 3-point lines (vertical)
        ax.plot([0,0], [25-corner_dist, 25+corner_dist], color=line_color, lw=lw)  # left corner
        ax.plot([court_length, court_length], [25-corner_dist, 25+corner_dist], color=line_color, lw=lw)  # right corner
        
        ax.set_xlim(0, court_length)
        ax.set_ylim(0, court_width)
        ax.set_aspect('equal')
        ax.axis('off')
        return ax

    def _define_court_zones(self):
        """
        Define court zones for shot analysis matching the NCAA court layout.

        Returns:
            dict: Dictionary mapping zone names to coordinate boundaries
        """
        # NCAA Court dimensions (94 x 50 feet)
        court_width = self.court_width  # 94
        court_height = self.court_height  # 50
        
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
        
        # Extended zones to cover areas just outside paint
        extended_paint_y2 = paint_y2 + 5  # Extend 5 feet beyond paint
        
        return {
            'left_paint': {
                'x_range': (left_paint_x1, left_paint_x2),
                'y_range': (paint_y1, extended_paint_y2),
                'name': 'Left Paint'
            },
            'right_paint': {
                'x_range': (right_paint_x1, right_paint_x2),
                'y_range': (paint_y1, extended_paint_y2),
                'name': 'Right Paint'
            },
            'left_mid_range': {
                'x_range': (paint_length, left_basket_x + three_point_radius),
                'y_range': (paint_y1, extended_paint_y2),
                'name': 'Left Mid-Range'
            },
            'right_mid_range': {
                'x_range': (right_basket_x - three_point_radius, right_paint_x1),
                'y_range': (paint_y1, extended_paint_y2),
                'name': 'Right Mid-Range'
            },
            'left_three_point': {
                'x_range': (0, left_basket_x + three_point_radius),
                'y_range': (0, paint_y1),
                'name': 'Left 3-Point'
            },
            'right_three_point': {
                'x_range': (right_basket_x - three_point_radius, court_width),
                'y_range': (0, paint_y1),
                'name': 'Right 3-Point'
            },
            'center_three_point': {
                'x_range': (left_basket_x + three_point_radius, right_basket_x - three_point_radius),
                'y_range': (0, paint_y1),
                'name': 'Center 3-Point'
            }
        }

    def generate_player_shot_chart(self, player_id, shot_data, team_id, save_path=None):
        """
        Generate an individual shot chart for a specific player.

        Args:
            player_id (int): ID of the player
            shot_data (dict): Shot data for the player
            team_id (int): Team ID of the player
            save_path (str): Path to save the chart image

        Returns:
            matplotlib.figure.Figure: The generated shot chart figure
        """
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        
        # Draw court background
        self._draw_court_background(ax)
        
        # Plot shots
        made_shots = [shot for shot in shot_data['shots'] if shot['outcome'] == 'made']
        missed_shots = [shot for shot in shot_data['shots'] if shot['outcome'] == 'missed']
        
        # Plot made shots
        if made_shots:
            made_x = [shot['location'][0] for shot in made_shots]
            made_y = [shot['location'][1] for shot in made_shots]
            ax.scatter(made_x, made_y, c=self.made_color, marker='o', s=80, 
                      label=f'Made ({len(made_shots)})', alpha=0.8, edgecolors='black', linewidth=1)
        
        # Plot missed shots
        if missed_shots:
            missed_x = [shot['location'][0] for shot in missed_shots]
            missed_y = [shot['location'][1] for shot in missed_shots]
            ax.scatter(missed_x, missed_y, c=self.missed_color, marker='x', s=80, 
                      label=f'Missed ({len(missed_shots)})', alpha=0.8, linewidth=2)
        
        # Add shot type annotations
        for shot in shot_data['shots']:
            x, y = shot['location']
            shot_type = shot.get('shot_type', 'Unknown')
            shot_zone = shot.get('shot_zone', 'Unknown')
            outcome = shot['outcome']
            
            # Add text annotation
            ax.annotate(f'{shot_type}\n{shot_zone}\n{outcome.upper()}', 
                       (x, y), xytext=(5, 5), textcoords='offset points',
                       fontsize=8, ha='left', va='bottom',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
        
        # Add title and statistics
        total_shots = len(shot_data['shots'])
        shooting_percentage = (shot_data['made'] / total_shots * 100) if total_shots > 0 else 0
        
        ax.set_title(f'Player {player_id} (Team {team_id}) Shot Chart\n'
                    f'Total Shots: {total_shots} | '
                    f'Made: {shot_data["made"]} | '
                    f'Missed: {shot_data["missed"]} | '
                    f'FG%: {shooting_percentage:.1f}%', 
                    fontsize=14, fontweight='bold')
        
        ax.legend()
        ax.set_xlim(0, self.court_width)
        ax.set_ylim(0, self.court_height)
        ax.set_aspect('equal')
        ax.invert_yaxis()  # Invert Y-axis to match basketball court orientation
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig

    def generate_team_shot_chart(self, team_id, team_shots, save_path=None):
        """
        Generate a team shot chart with heatmap overlay.

        Args:
            team_id (int): Team ID
            team_shots (list): List of shots for the team
            save_path (str): Path to save the chart image

        Returns:
            matplotlib.figure.Figure: The generated team shot chart figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        
        # Left subplot: Individual shots
        self._draw_court_background(ax1)
        
        made_shots = [shot for shot in team_shots if shot['outcome'] == 'made']
        missed_shots = [shot for shot in team_shots if shot['outcome'] == 'missed']
        
        if made_shots:
            made_x = [shot['location'][0] for shot in made_shots]
            made_y = [shot['location'][1] for shot in made_shots]
            ax1.scatter(made_x, made_y, c=self.made_color, marker='o', s=80, 
                       label=f'Made ({len(made_shots)})', alpha=0.6)
        
        if missed_shots:
            missed_x = [shot['location'][0] for shot in missed_shots]
            missed_y = [shot['location'][1] for shot in missed_shots]
            ax1.scatter(missed_x, missed_y, c=self.missed_color, marker='x', s=80, 
                       label=f'Missed ({len(missed_shots)})', alpha=0.6)
        
        total_shots = len(team_shots)
        shooting_percentage = (len(made_shots) / total_shots * 100) if total_shots > 0 else 0
        
        ax1.set_title(f'Team {team_id} Shot Chart\n'
                     f'Total Shots: {total_shots} | '
                     f'Made: {len(made_shots)} | '
                     f'Missed: {len(missed_shots)} | '
                     f'FG%: {shooting_percentage:.1f}%', 
                     fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.set_xlim(0, self.court_width)
        ax1.set_ylim(0, self.court_height)
        ax1.set_aspect('equal')
        ax1.invert_yaxis()
        
        # Right subplot: Heatmap
        self._draw_court_background(ax2)
        self._create_shot_heatmap(ax2, team_shots)
        
        ax2.set_title(f'Team {team_id} Shot Frequency Heatmap', fontsize=12, fontweight='bold')
        ax2.set_xlim(0, self.court_width)
        ax2.set_ylim(0, self.court_height)
        ax2.set_aspect('equal')
        ax2.invert_yaxis()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig

    def generate_overall_shot_chart(self, all_shots, save_path=None):
        """
        Generate an overall shot chart showing all shots from the game.

        Args:
            all_shots (list): List of all shots from the game
            save_path (str): Path to save the chart image

        Returns:
            matplotlib.figure.Figure: The generated overall shot chart figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        
        # Left subplot: All shots
        self._draw_court_background(ax1)
        
        made_shots = [shot for shot in all_shots if shot['outcome'] == 'made']
        missed_shots = [shot for shot in all_shots if shot['outcome'] == 'missed']
        
        if made_shots:
            made_x = [shot['location'][0] for shot in made_shots]
            made_y = [shot['location'][1] for shot in made_shots]
            ax1.scatter(made_x, made_y, c=self.made_color, marker='o', s=60, 
                       label=f'Made ({len(made_shots)})', alpha=0.5)
        
        if missed_shots:
            missed_x = [shot['location'][0] for shot in missed_shots]
            missed_y = [shot['location'][1] for shot in missed_shots]
            ax1.scatter(missed_x, missed_y, c=self.missed_color, marker='x', s=60, 
                       label=f'Missed ({len(missed_shots)})', alpha=0.5)
        
        total_shots = len(all_shots)
        shooting_percentage = (len(made_shots) / total_shots * 100) if total_shots > 0 else 0
        
        ax1.set_title(f'Overall Game Shot Chart\n'
                     f'Total Shots: {total_shots} | '
                     f'Made: {len(made_shots)} | '
                     f'Missed: {len(missed_shots)} | '
                     f'FG%: {shooting_percentage:.1f}%', 
                     fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.set_xlim(0, self.court_width)
        ax1.set_ylim(0, self.court_height)
        ax1.set_aspect('equal')
        ax1.invert_yaxis()
        
        # Right subplot: Heatmap
        self._draw_court_background(ax2)
        self._create_shot_heatmap(ax2, all_shots)
        
        ax2.set_title('Overall Game Shot Frequency Heatmap', fontsize=12, fontweight='bold')
        ax2.set_xlim(0, self.court_width)
        ax2.set_ylim(0, self.court_height)
        ax2.set_aspect('equal')
        ax2.invert_yaxis()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig

    def _draw_court_background(self, ax):
        """
        Draw the NCAA court background using the proper court layout.

        Args:
            ax: Matplotlib axes object
        """
        # Use the NCAA court drawing function
        self.draw_ncaa_court(ax=ax, court_color='#F5F5DC', line_color='black', lw=1.5)

    def gaussian_kernel(self, size, sigma):
        """Create a 2D Gaussian kernel for smoothing."""
        kernel = np.zeros((size, size))
        center = size // 2
        
        for i in range(size):
            for j in range(size):
                x, y = i - center, j - center
                kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))
        
        return kernel / np.sum(kernel)
    
    def _create_shot_heatmap(self, ax, shots, bins=(188, 100), sigma=3.0):
        """
        Create a shot heatmap using the basketball court image as background.

        Args:
            ax: Matplotlib axes object
            shots (list): List of shots to visualize
            bins (tuple): Number of bins for histogram (width, height) - not used in new implementation
            sigma (float): Standard deviation for Gaussian smoothing - not used in new implementation
        """
        if not shots:
            return
        
        # Load the basketball court image
        import os
        # Try multiple possible paths for the court image
        possible_paths = [
            'images/basketball_court.png',
            '../images/basketball_court.png',
            os.path.join(os.path.dirname(__file__), '..', 'images', 'basketball_court.png')
        ]
        
        court_image_path = None
        for path in possible_paths:
            if os.path.exists(path):
                court_image_path = path
                break
        
        if court_image_path is None:
            print(f"Warning: Could not find court image in any of these paths: {possible_paths}")
            return
        try:
            court_img = cv2.imread(court_image_path)
            if court_img is None:
                print(f"Warning: Could not load court image from {court_image_path}")
                return
            
            # Convert BGR to RGB for matplotlib
            court_img_rgb = cv2.cvtColor(court_img, cv2.COLOR_BGR2RGB)
            
            # Get court image dimensions
            court_height, court_width = court_img_rgb.shape[:2]
            
            # Create a heatmap overlay on the court image
            heatmap_overlay = np.zeros((court_height, court_width), dtype=np.float32)
            
            # Extract shot locations and convert to court image coordinates
            for shot in shots:
                x_ncaa, y_ncaa = shot['location']
                
                # Convert NCAA coordinates (0-94, 0-50) to court image coordinates
                x_img = int(x_ncaa * court_width / 94)
                y_img = int(y_ncaa * court_height / 50)
                
                # Ensure coordinates are within image bounds
                x_img = max(0, min(court_width - 1, x_img))
                y_img = max(0, min(court_height - 1, y_img))
                
                # Add shot to heatmap (create a small circular region around each shot)
                shot_radius = 15  # pixels
                for dy in range(-shot_radius, shot_radius + 1):
                    for dx in range(-shot_radius, shot_radius + 1):
                        nx, ny = x_img + dx, y_img + dy
                        if 0 <= nx < court_width and 0 <= ny < court_height:
                            distance = np.sqrt(dx*dx + dy*dy)
                            if distance <= shot_radius:
                                # Gaussian falloff for smooth heatmap
                                intensity = np.exp(-(distance**2) / (2 * (shot_radius/3)**2))
                                heatmap_overlay[ny, nx] += intensity
            
            # Normalize heatmap
            if heatmap_overlay.max() > 0:
                heatmap_overlay = heatmap_overlay / heatmap_overlay.max()
            
            # Create the composite image
            # Convert court image to float for blending
            court_float = court_img_rgb.astype(np.float32) / 255.0
            
            # Create colored heatmap (red for high frequency)
            heatmap_colored = np.zeros((court_height, court_width, 3), dtype=np.float32)
            heatmap_colored[:, :, 0] = heatmap_overlay  # Red channel
            heatmap_colored[:, :, 1] = heatmap_overlay * 0.3  # Some green for orange effect
            heatmap_colored[:, :, 2] = heatmap_overlay * 0.1  # Some blue for warmth
            
            # Blend court image with heatmap
            alpha = 0.6  # Heatmap transparency
            composite = court_float * (1 - alpha * heatmap_overlay[:, :, np.newaxis]) + heatmap_colored * alpha
            
            # Display the composite image
            extent = [0, 94, 0, 50]  # NCAA court dimensions
            ax.imshow(composite, extent=extent, aspect='auto', origin='lower')
            
            # Add individual shot markers for better visibility
            made_shots = [shot for shot in shots if shot['outcome'] == 'made']
            missed_shots = [shot for shot in shots if shot['outcome'] == 'missed']
            
            if made_shots:
                made_x = [shot['location'][0] for shot in made_shots]
                made_y = [shot['location'][1] for shot in made_shots]
                ax.scatter(made_x, made_y, c='#00FF00', marker='o', s=30, 
                          alpha=0.8, edgecolors='black', linewidth=0.5, label=f'Made ({len(made_shots)})')
            
            if missed_shots:
                missed_x = [shot['location'][0] for shot in missed_shots]
                missed_y = [shot['location'][1] for shot in missed_shots]
                ax.scatter(missed_x, missed_y, c='#FF0000', marker='x', s=30, 
                          alpha=0.8, linewidth=1.5, label=f'Missed ({len(missed_shots)})')
            
            # Add legend
            if made_shots or missed_shots:
                ax.legend(loc='upper right', fontsize=8)
            
        except Exception as e:
            print(f"Error creating court-based heatmap: {e}")
            # Fallback to original method if court image fails
            self._create_shot_heatmap_fallback(ax, shots, bins, sigma)
    
    def _create_shot_heatmap_fallback(self, ax, shots, bins=(188, 100), sigma=3.0):
        """
        Fallback method using the original Gaussian smoothing approach.

        Args:
            ax: Matplotlib axes object
            shots (list): List of shots to visualize
            bins (tuple): Number of bins for histogram (width, height)
            sigma (float): Standard deviation for Gaussian smoothing
        """
        if not shots:
            return
        
        # Extract shot locations
        x_coords = [shot['location'][0] for shot in shots]
        y_coords = [shot['location'][1] for shot in shots]
        
        # Create 2D histogram
        x_edges = np.linspace(0, 94, bins[0]+1)
        y_edges = np.linspace(0, 50, bins[1]+1)
        H, xedges, yedges = np.histogram2d(x_coords, y_coords, bins=[x_edges, y_edges])
        
        # Apply Gaussian smoothing
        kernel_size = int(max(3, np.ceil(sigma*6)))
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel = self.gaussian_kernel(size=kernel_size, sigma=sigma)
        H_smooth = fftconvolve(H, kernel, mode='same')
        
        # Normalize for visualization
        H_vis = H_smooth / (H_smooth.max() if H_smooth.max() != 0 else 1.0)
        
        # Create heatmap overlay
        extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
        im = ax.imshow(np.rot90(H_vis), extent=extent, cmap='Reds', alpha=0.8, 
                      aspect='auto', origin='lower')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, shrink=0.8, aspect=20)
        cbar.set_label('Shot Frequency', fontsize=10)
        cbar.ax.tick_params(labelsize=8)

    def generate_zone_analysis(self, shot_data, save_path=None):
        """
        Generate a zone-based shooting analysis chart.

        Args:
            shot_data (dict): Shot chart data organized by player and team
            save_path (str): Path to save the chart image

        Returns:
            matplotlib.figure.Figure: The generated zone analysis figure
        """
        fig, ax = plt.subplots(1, 1, figsize=(15, 10))
        
        # Analyze shots by zone
        zone_stats = {}
        for zone_name, zone_info in self.court_zones.items():
            zone_stats[zone_name] = {'made': 0, 'missed': 0, 'total': 0}
        
        # Count shots by zone - handle different data structures
        all_shots = shot_data.get('all_shots', [])
        if not all_shots and 'by_player' in shot_data:
            # If all_shots is empty, collect shots from by_player
            for player_id, player_data in shot_data['by_player'].items():
                if isinstance(player_data, dict) and 'shots' in player_data:
                    all_shots.extend(player_data['shots'])
        
        for shot in all_shots:
            x, y = shot['location']
            for zone_name, zone_info in self.court_zones.items():
                x_range = zone_info['x_range']
                y_range = zone_info['y_range']
                
                if x_range[0] <= x <= x_range[1] and y_range[0] <= y <= y_range[1]:
                    zone_stats[zone_name]['total'] += 1
                    if shot['outcome'] == 'made':
                        zone_stats[zone_name]['made'] += 1
                    else:
                        zone_stats[zone_name]['missed'] += 1
                    break
        
        # Create bar chart
        zones = list(zone_stats.keys())
        made_counts = [zone_stats[zone]['made'] for zone in zones]
        missed_counts = [zone_stats[zone]['missed'] for zone in zones]
        percentages = [(zone_stats[zone]['made'] / zone_stats[zone]['total'] * 100) 
                      if zone_stats[zone]['total'] > 0 else 0 for zone in zones]
        
        x_pos = np.arange(len(zones))
        width = 0.35
        
        bars1 = ax.bar(x_pos - width/2, made_counts, width, label='Made', color=self.made_color, alpha=0.7)
        bars2 = ax.bar(x_pos + width/2, missed_counts, width, label='Missed', color=self.missed_color, alpha=0.7)
        
        # Add percentage labels
        for i, (made, total) in enumerate(zip(made_counts, [zone_stats[zone]['total'] for zone in zones])):
            if total > 0:
                percentage = (made / total) * 100
                ax.text(i, max(made, missed_counts[i]) + 0.5, f'{percentage:.1f}%', 
                       ha='center', va='bottom', fontweight='bold')
        
        ax.set_xlabel('Court Zone')
        ax.set_ylabel('Number of Shots')
        ax.set_title('Shooting Performance by Court Zone', fontsize=14, fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels([self.court_zones[zone]['name'] for zone in zones], rotation=45)
        ax.legend()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig

    def generate_all_charts(self, shot_chart_data, output_dir='shot_charts'):
        """
        Generate all shot charts and save them to the specified directory.

        Args:
            shot_chart_data (dict): Complete shot chart data
            output_dir (str): Directory to save all charts

        Returns:
            list: List of generated chart file paths
        """
        import os
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        generated_files = []
        
        # Generate individual player charts
        for player_id, player_data in shot_chart_data['by_player'].items():
            if player_data['shots']:  # Only generate if player has shots
                file_path = os.path.join(output_dir, f'player_{player_id}_shot_chart.png')
                fig = self.generate_player_shot_chart(player_id, player_data, player_data['team'], file_path)
                plt.close(fig)
                generated_files.append(file_path)
        
        # Generate team charts
        for team_id in [1, 2]:
            team_shots = shot_chart_data['by_team'][team_id]
            if team_shots:  # Only generate if team has shots
                file_path = os.path.join(output_dir, f'team_{team_id}_shot_chart.png')
                fig = self.generate_team_shot_chart(team_id, team_shots, file_path)
                plt.close(fig)
                generated_files.append(file_path)
        
        # Generate overall chart
        if shot_chart_data['all_shots']:
            file_path = os.path.join(output_dir, 'overall_shot_chart.png')
            fig = self.generate_overall_shot_chart(shot_chart_data['all_shots'], file_path)
            plt.close(fig)
            generated_files.append(file_path)
            
            # Generate zone analysis
            file_path = os.path.join(output_dir, 'zone_analysis.png')
            fig = self.generate_zone_analysis(shot_chart_data, file_path)
            plt.close(fig)
            generated_files.append(file_path)
        
        return generated_files
