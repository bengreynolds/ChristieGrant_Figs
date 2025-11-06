# Script to plot R_Hand trajectories for reach-training grant
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy import interpolate
from scipy.ndimage import gaussian_filter1d

def smooth_trajectory(x_coords, y_coords, z_coords, interp_points=100, sigma=2.0):
    """
    Smooth trajectory by interpolating and applying Gaussian filter.
    
    Parameters:
    - x_coords, y_coords, z_coords: Original trajectory coordinates
    - interp_points: Number of points for interpolation
    - sigma: Standard deviation for Gaussian filter (smoothing strength)
    
    Returns:
    - Smoothed x, y, z coordinates
    """
    if len(x_coords) < 3:  # Need at least 3 points for interpolation
        return x_coords, y_coords, z_coords
    
    # Create parameter t for interpolation (0 to 1)
    t_original = np.linspace(0, 1, len(x_coords))
    t_interp = np.linspace(0, 1, interp_points)
    
    try:
        # Interpolate each coordinate
        f_x = interpolate.interp1d(t_original, x_coords, kind='cubic', bounds_error=False, fill_value='extrapolate')
        f_y = interpolate.interp1d(t_original, y_coords, kind='cubic', bounds_error=False, fill_value='extrapolate')
        f_z = interpolate.interp1d(t_original, z_coords, kind='cubic', bounds_error=False, fill_value='extrapolate')
        
        # Get interpolated coordinates
        x_interp = f_x(t_interp)
        y_interp = f_y(t_interp)
        z_interp = f_z(t_interp)
        
        # Apply Gaussian smoothing
        x_smooth = gaussian_filter1d(x_interp, sigma=sigma)
        y_smooth = gaussian_filter1d(y_interp, sigma=sigma)
        z_smooth = gaussian_filter1d(z_interp, sigma=sigma)
        
        return x_smooth, y_smooth, z_smooth
        
    except Exception as e:
        print(f"Smoothing failed, using original data: {e}")
        return x_coords, y_coords, z_coords

def smooth_trajectory_2d(x_coords, z_coords, interp_points=100, sigma=2.0):
    """
    Smooth 2D trajectory by interpolating and applying Gaussian filter.
    
    Parameters:
    - x_coords, z_coords: Original trajectory coordinates  
    - interp_points: Number of points for interpolation
    - sigma: Standard deviation for Gaussian filter (smoothing strength)
    
    Returns:
    - Smoothed x, z coordinates
    """
    if len(x_coords) < 3:  # Need at least 3 points for interpolation
        return x_coords, z_coords
    
    # Create parameter t for interpolation (0 to 1)
    t_original = np.linspace(0, 1, len(x_coords))
    t_interp = np.linspace(0, 1, interp_points)
    
    try:
        # Interpolate each coordinate
        f_x = interpolate.interp1d(t_original, x_coords, kind='cubic', bounds_error=False, fill_value='extrapolate')
        f_z = interpolate.interp1d(t_original, z_coords, kind='cubic', bounds_error=False, fill_value='extrapolate')
        
        # Get interpolated coordinates
        x_interp = f_x(t_interp)
        z_interp = f_z(t_interp)
        
        # Apply Gaussian smoothing
        x_smooth = gaussian_filter1d(x_interp, sigma=sigma)
        z_smooth = gaussian_filter1d(z_interp, sigma=sigma)
        
        return x_smooth, z_smooth
        
    except Exception as e:
        print(f"2D Smoothing failed, using original data: {e}")
        return x_coords, z_coords

def plot_rhand_trajectory_3d(data_paths_mm, curated_paths, end_var='end', save_dir=None, tag=None, bare=False, interactive=False, smooth=False):
    """
    Plot individual R_Hand trajectories in 3D based on curated data indices.
    
    Parameters:
    - data_paths_mm: Path to HDF5 file or list of paths for multiple sessions
    - curated_paths: Path to Excel file or list of paths for multiple sessions
    - end_var: 'max' to stop at reachMax, 'end' to stop at reachEnd
    - save_dir: Directory to save the plot (optional)
    - tag: Custom tag for filename, if None uses session IDs
    - bare: If True, hide grid/axes and show coordinate arrows at origin
    - interactive: If True, enable trajectory selection and deletion
    - smooth: If True, apply interpolation and smoothing to trajectories
    """
    # Handle single or multiple sessions
    if isinstance(data_paths_mm, str):
        data_paths_mm = [data_paths_mm]
        curated_paths = [curated_paths]
    
    # Extract session IDs from file paths
    session_ids = []
    for path in data_paths_mm:
        # Extract session ID from filename (assumes format with session ID before _filtered3D.h5)
        filename = os.path.basename(path)
        session_id = filename.replace('_filtered3D.h5', '')
        session_ids.append(session_id)
    
    # Create filename
    if tag is not None:
        filename_base = tag
    else:
        filename_base = '_'.join(session_ids) if len(session_ids) > 1 else session_ids[0]
    
    # Create 3D plot
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Color mapping for behaviors
    behavior_colors = {
        'dropped': 'red',
        'grabbed': 'green', 
        'missed': 'purple'
    }
    
    # Storage for interactive mode
    if interactive:
        trajectory_data = []  # Store trajectory info for interaction
        line_objects = []     # Store line objects for manipulation
        selected_trajectories = set()  # Track selected trajectories
    
    # Collect all valid start frames from all sessions
    all_valid_start_frames = []
    
    # Process each session
    for session_idx, (data_path_mm, curated_path) in enumerate(zip(data_paths_mm, curated_paths)):
        # Load data for this session
        data_mm = pd.read_hdf(data_path_mm)
        curated_data = pd.read_excel(curated_path)
        
        # Get valid start frames for this session
        for idx, row in curated_data.iterrows():
            init_frame = int(row['reachInit'])
            final_frame = int(row['reachMax']) if end_var == 'max' else int(row['reachEnd'])
            if init_frame < len(data_mm) and final_frame < len(data_mm) and init_frame <= final_frame:
                all_valid_start_frames.append(init_frame)
    
    # Create colormap for start frames
    if all_valid_start_frames:
        # Get unique start frames and sort them
        unique_start_frames = sorted(list(set(all_valid_start_frames)))
        num_unique = len(unique_start_frames)
        
        # Create color map for each unique start frame
        colors = plt.cm.viridis(np.linspace(0, 1, num_unique))
        
        # Create mapping from start frame to color
        frame_to_color = {frame: colors[i] for i, frame in enumerate(unique_start_frames)}
        
        def get_frame_color(frame):
            return frame_to_color.get(frame, 'blue')
    
    # Plot trajectories from all sessions
    for session_idx, (data_path_mm, curated_path) in enumerate(zip(data_paths_mm, curated_paths)):
        # Load data for this session
        data_mm = pd.read_hdf(data_path_mm)
        curated_data = pd.read_excel(curated_path)
        
        # Plot each trajectory
        for idx, row in curated_data.iterrows():
            init_frame = int(row['reachInit'])
            max_frame = int(row['reachMax'])
            end_frame = int(row['reachEnd'])
            behavior = row['behaviors']
            
            # Determine end point based on end_var
            if end_var == 'max':
                final_frame = max_frame
            else:  # end_var == 'end'
                final_frame = end_frame
            
            # Check if frame indices are valid
            if init_frame >= len(data_mm) or final_frame >= len(data_mm) or init_frame > final_frame:
                print(f"Skipping invalid trajectory {idx}: init={init_frame}, final={final_frame}, data_len={len(data_mm)}")
                continue
            
            # Extract R_Hand coordinates
            x_coords = data_mm['R_Hand']['x'].values[init_frame:final_frame+1]
            y_coords = data_mm['R_Hand']['y'].values[init_frame:final_frame+1]
            z_coords = data_mm['R_Hand']['z'].values[init_frame:final_frame+1]
            
            # Skip if no data points
            if len(x_coords) == 0:
                print(f"Skipping empty trajectory {idx}")
                continue
            
            # Apply smoothing if requested
            if smooth:
                x_coords, y_coords, z_coords = smooth_trajectory(x_coords, y_coords, z_coords)
            
            # Plot trajectory line in gray
            line = ax.plot(x_coords, y_coords, z_coords, alpha=0.7, linewidth=2, color='gray')[0]
            
            # Add black circle at start point (always black)
            ax.scatter(x_coords[0], y_coords[0], z_coords[0], 
                      c='black', s=80, alpha=0.9, edgecolors='white', linewidths=1)
            
            # Store trajectory data for interactive mode
            if interactive:
                trajectory_data.append({
                    'session_idx': session_idx,
                    'row_idx': idx,
                    'init_frame': init_frame,
                    'final_frame': final_frame,
                    'behavior': behavior,
                    'coords': (x_coords, y_coords, z_coords)
                })
                line_objects.append(line)
            
            # Add colored circle at the end point based on behavior (black if bare mode)
            if bare:
                end_color = 'black'
            else:
                end_color = behavior_colors.get(behavior, 'black')
            ax.scatter(x_coords[-1], y_coords[-1], z_coords[-1], 
                      c=end_color, s=100, alpha=0.8)
    
    # Set labels and title
    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_zlabel('Z (mm)')
    ax.set_title(f'R_Hand 3D Trajectories (ending at {end_var})')
    
    # Get current axis limits and invert Y and Z by reversing their limits
    xlims = ax.get_xlim()
    ylims = ax.get_ylim()
    zlims = ax.get_zlim()
    
    # Manually invert Y and Z axes by setting reversed limits
    ax.set_xlim(xlims)  # Keep X as is
    # ax.set_ylim(ylims[1], ylims[0])  # Reverse Y axis
    ax.set_zlim(zlims[1], zlims[0])  # Reverse Z axis
    
    # Handle bare mode - hide axes/grid and add coordinate arrows
    if bare:
        # Hide axes, labels, and grid
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.set_zlabel('')
        ax.grid(False)
        ax.set_title('')
        
        # Remove the panes (background)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor('white')
        ax.yaxis.pane.set_edgecolor('white')
        ax.zaxis.pane.set_edgecolor('white')
        
        # Add coordinate arrows at bottom left corner
        x_min, x_max = xlims
        y_min, y_max = ylims
        z_min, z_max = zlims
        
        # Position arrows in bottom left corner with some margin
        margin_x = (x_max - x_min) * 0.1
        margin_y = (y_max - y_min) * 0.1
        margin_z = (z_max - z_min) * 0.1
        
        arrow_x = x_min + margin_x
        arrow_y = y_min + margin_y
        arrow_z = z_min + margin_z
        
        # Arrow length as fraction of axis range
        arrow_length = min(x_max - x_min, y_max - y_min, z_max - z_min) * 0.15
        
        # X arrow (red)
        ax.quiver(arrow_x, arrow_y, arrow_z, arrow_length, 0, 0, color='red', arrow_length_ratio=0.1, linewidth=3)
        ax.text(arrow_x + arrow_length * 1.2, arrow_y, arrow_z, 'X', color='red', fontsize=12, fontweight='bold')
        
        # Y arrow (green)  
        ax.quiver(arrow_x, arrow_y, arrow_z, 0, arrow_length, 0, color='green', arrow_length_ratio=0.1, linewidth=3)
        ax.text(arrow_x, arrow_y + arrow_length * 1.2, arrow_z, 'Y', color='green', fontsize=12, fontweight='bold')
        
        # Z arrow (blue) - pointing down (negative direction)
        ax.quiver(arrow_x, arrow_y, arrow_z, 0, 0, -arrow_length, color='blue', arrow_length_ratio=0.1, linewidth=3)
        ax.text(arrow_x, arrow_y, arrow_z - arrow_length * 1.2, 'Z', color='blue', fontsize=12, fontweight='bold')
        
        # Add individual scale bars for each axis (1mm each)
        scale_bar_length = 1  # 1 mm scale bar
        scale_offset = arrow_length * 2.0  # Distance from arrows
        
        # X-direction scale bar (red) - parallel to X arrow
        scale_x_start = arrow_x + scale_offset
        ax.plot([scale_x_start, scale_x_start + scale_bar_length], [arrow_y, arrow_y], [arrow_z, arrow_z], 
               color='red', linewidth=3)
        ax.text(scale_x_start + scale_bar_length/2, arrow_y + (y_max - y_min) * 0.02, arrow_z, 
               '1mm X', ha='center', va='bottom', fontsize=9, fontweight='bold', color='red')
        
        # Y-direction scale bar (green) - parallel to Y arrow
        scale_y_start = arrow_y + scale_offset
        ax.plot([arrow_x, arrow_x], [scale_y_start, scale_y_start + scale_bar_length], [arrow_z, arrow_z], 
               color='green', linewidth=3)
        ax.text(arrow_x + (x_max - x_min) * 0.02, scale_y_start + scale_bar_length/2, arrow_z, 
               '1mm Y', ha='left', va='center', fontsize=9, fontweight='bold', color='green')
        
        # Z-direction scale bar (blue) - parallel to Z arrow (downward)
        scale_z_start = arrow_z - scale_offset
        ax.plot([arrow_x, arrow_x], [arrow_y, arrow_y], [scale_z_start, scale_z_start - scale_bar_length], 
               color='blue', linewidth=3)
        ax.text(arrow_x + (x_max - x_min) * 0.02, arrow_y, scale_z_start - scale_bar_length/2, 
               '1mm Z', ha='left', va='center', fontsize=9, fontweight='bold', color='blue')
    
    # Add legend for behaviors (only if not bare mode)
    if not bare:
        behavior_legend_elements = [plt.Line2D([0], [0], marker='o', color='w', 
                                              markerfacecolor=color, markersize=10, label=behavior)
                                   for behavior, color in behavior_colors.items()]
        
        # Add legend for start frame colors
        if all_valid_start_frames:
            frame_legend_elements = []
            for i, start_frame in enumerate(unique_start_frames):
                label = f"Start: {start_frame}"
                frame_legend_elements.append(plt.Line2D([0], [0], color='gray', linewidth=3, label=label))
            
            # Create two legends
            behavior_legend = ax.legend(handles=behavior_legend_elements, loc='upper right', title='End Point (Behavior)')
            frame_legend = ax.legend(handles=frame_legend_elements, loc='upper left', title='Line Color (Start Frame)')
            ax.add_artist(behavior_legend)  # Keep both legends
        else:
            ax.legend(handles=behavior_legend_elements)
    
    # Add interactive functionality
    if interactive:
        def on_click(event):
            """Handle mouse clicks to select/deselect trajectories"""
            if event.inaxes != ax:
                return
            
            # Find closest trajectory to click point
            min_dist = float('inf')
            closest_idx = -1
            
            for i, (line, traj_data) in enumerate(zip(line_objects, trajectory_data)):
                if line.get_visible():  # Only consider visible trajectories
                    x_coords, y_coords, z_coords = traj_data['coords']
                    
                    # Simplified approach: use 2D projection (ignore Z for click detection)
                    # Calculate distance from click to trajectory points in X-Y plane
                    distances = np.sqrt((x_coords - event.xdata)**2 + (y_coords - event.ydata)**2)
                    min_traj_dist = np.min(distances)
                    
                    if min_traj_dist < min_dist:
                        min_dist = min_traj_dist
                        closest_idx = i
            
            # Toggle selection if trajectory found within reasonable distance
            x_range = xlims[1] - xlims[0]
            y_range = ylims[1] - ylims[0]
            threshold = max(x_range, y_range) * 0.8  # 80% of the larger axis range
            if closest_idx >= 0 and min_dist < threshold:
                if closest_idx in selected_trajectories:
                    # Deselect - change back to gray
                    selected_trajectories.remove(closest_idx)
                    line_objects[closest_idx].set_color('gray')
                    line_objects[closest_idx].set_linewidth(2)
                    # Remove text label for this trajectory
                    for txt in ax.texts[:]:
                        if hasattr(txt, 'trajectory_id') and txt.trajectory_id == closest_idx:
                            txt.remove()
                else:
                    # Select - highlight in red
                    selected_trajectories.add(closest_idx)
                    line_objects[closest_idx].set_color('red')
                    line_objects[closest_idx].set_linewidth(4)
                    # Add start frame text label at end point
                    traj_data = trajectory_data[closest_idx]
                    x_coords, y_coords, z_coords = traj_data['coords']
                    start_frame = traj_data['init_frame']
                    txt = ax.text(x_coords[-1], y_coords[-1], z_coords[-1], f' {start_frame}', 
                                 fontsize=10, color='red', fontweight='bold')
                    txt.trajectory_id = closest_idx  # Store trajectory ID for removal
                
                plt.draw()
                print(f"Trajectory {closest_idx}: {'Selected' if closest_idx in selected_trajectories else 'Deselected'}")
            else:
                print(f"No trajectory found near click (closest distance: {min_dist:.1f} data units)")
        
        def on_key(event):
            """Handle key presses for trajectory deletion"""
            if event.key == 'd' and selected_trajectories:
                # Delete selected trajectories
                for idx in sorted(selected_trajectories, reverse=True):
                    line_objects[idx].set_visible(False)
                    print(f"Deleted trajectory {idx}")
                
                selected_trajectories.clear()
                plt.draw()
                print(f"Deleted {len(selected_trajectories)} trajectories. Press 'r' to reset.")
            
            elif event.key == 'r':
                # Reset all trajectories to visible
                for line in line_objects:
                    line.set_visible(True)
                    line.set_color('gray')
                    line.set_linewidth(2)
                selected_trajectories.clear()
                plt.draw()
                print("Reset all trajectories to visible")
        
        # Connect event handlers
        fig.canvas.mpl_connect('button_press_event', on_click)
        fig.canvas.mpl_connect('key_press_event', on_key)
        
        # Add instructions
        if not bare:
            ax.text2D(0.02, 0.98, "Interactive Mode:\nClick: Select/Deselect trajectory\nD: Delete selected\nR: Reset all\nESC: Deselect all", 
                     transform=ax.transAxes, fontsize=10, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Save if directory provided
    if save_dir:
        save_path = os.path.join(save_dir, f'{filename_base}_3d_trajectories_{end_var}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def plot_rhand_trajectory_2d_zx(data_paths_mm, curated_paths, end_var='end', save_dir=None, tag=None, bare=False, interactive=False, smooth=False):
    """
    Plot individual R_Hand trajectories in 2D (Z vs X) based on curated data indices.
    
    Parameters:
    - data_paths_mm: Path to HDF5 file or list of paths for multiple sessions
    - curated_paths: Path to Excel file or list of paths for multiple sessions
    - end_var: 'max' to stop at reachMax, 'end' to stop at reachEnd
    - save_dir: Directory to save the plot (optional)
    - tag: Custom tag for filename, if None uses session IDs
    - bare: If True, hide grid/axes and show coordinate arrows at origin
    - interactive: If True, enable trajectory selection and deletion
    - smooth: If True, apply interpolation and smoothing to trajectories
    """
    # Handle single or multiple sessions
    if isinstance(data_paths_mm, str):
        data_paths_mm = [data_paths_mm]
        curated_paths = [curated_paths]
    
    # Extract session IDs from file paths
    session_ids = []
    for path in data_paths_mm:
        # Extract session ID from filename (assumes format with session ID before _filtered3D.h5)
        filename = os.path.basename(path)
        session_id = filename.replace('_filtered3D.h5', '')
        session_ids.append(session_id)
    
    # Create filename
    if tag is not None:
        filename_base = tag
    else:
        filename_base = '_'.join(session_ids) if len(session_ids) > 1 else session_ids[0]
    
    # Create 2D plot
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Color mapping for behaviors
    behavior_colors = {
        'dropped': 'red',
        'grabbed': 'green',
        'missed': 'purple'
    }
    
    # Storage for interactive mode
    if interactive:
        trajectory_data = []  # Store trajectory info for interaction
        line_objects = []     # Store line objects for manipulation
        selected_trajectories = set()  # Track selected trajectories
    
    # Collect all valid start frames from all sessions
    all_valid_start_frames = []
    
    # Process each session
    for session_idx, (data_path_mm, curated_path) in enumerate(zip(data_paths_mm, curated_paths)):
        # Load data for this session
        data_mm = pd.read_hdf(data_path_mm)
        curated_data = pd.read_excel(curated_path)
        
        # Get valid start frames for this session
        for idx, row in curated_data.iterrows():
            init_frame = int(row['reachInit'])
            final_frame = int(row['reachMax']) if end_var == 'max' else int(row['reachEnd'])
            if init_frame < len(data_mm) and final_frame < len(data_mm) and init_frame <= final_frame:
                all_valid_start_frames.append(init_frame)
    
    # Create colormap for start frames
    if all_valid_start_frames:
        # Get unique start frames and sort them
        unique_start_frames = sorted(list(set(all_valid_start_frames)))
        num_unique = len(unique_start_frames)
        
        # Create color map for each unique start frame
        colors = plt.cm.viridis(np.linspace(0, 1, num_unique))
        
        # Create mapping from start frame to color
        frame_to_color = {frame: colors[i] for i, frame in enumerate(unique_start_frames)}
        
        def get_frame_color(frame):
            return frame_to_color.get(frame, 'blue')
    
    # Plot trajectories from all sessions
    for session_idx, (data_path_mm, curated_path) in enumerate(zip(data_paths_mm, curated_paths)):
        # Load data for this session
        data_mm = pd.read_hdf(data_path_mm)
        curated_data = pd.read_excel(curated_path)
        
        # Plot each trajectory
        for idx, row in curated_data.iterrows():
            init_frame = int(row['reachInit'])
            max_frame = int(row['reachMax'])
            end_frame = int(row['reachEnd'])
            behavior = row['behaviors']
            
            # Determine end point based on end_var
            if end_var == 'max':
                final_frame = max_frame
            else:  # end_var == 'end'
                final_frame = end_frame
            
            # Check if frame indices are valid
            if init_frame >= len(data_mm) or final_frame >= len(data_mm) or init_frame > final_frame:
                print(f"Skipping invalid trajectory {idx}: init={init_frame}, final={final_frame}, data_len={len(data_mm)}")
                continue
            
            # Extract R_Hand X and Z coordinates
            x_coords = data_mm['R_Hand']['x'].values[init_frame:final_frame+1]
            z_coords = data_mm['R_Hand']['z'].values[init_frame:final_frame+1]
            
            # Skip if no data points
            if len(x_coords) == 0:
                print(f"Skipping empty trajectory {idx}")
                continue
            
            # Apply smoothing if requested
            if smooth:
                x_coords, z_coords = smooth_trajectory_2d(x_coords, z_coords)
            
            # Plot trajectory line in gray
            line = ax.plot(x_coords, z_coords, alpha=0.7, linewidth=2, color='gray')[0]
            
            # Add black circle at start point (always black)
            ax.scatter(x_coords[0], z_coords[0], 
                      c='black', s=80, alpha=0.9, edgecolors='white', linewidths=1)
            
            # Store trajectory data for interactive mode
            if interactive:
                trajectory_data.append({
                    'session_idx': session_idx,
                    'row_idx': idx,
                    'init_frame': init_frame,
                    'final_frame': final_frame,
                    'behavior': behavior,
                    'coords': (x_coords, z_coords)
                })
                line_objects.append(line)
            
            # Add colored circle at the end point based on behavior (black if bare mode)
            if bare:
                end_color = 'black'
            else:
                end_color = behavior_colors.get(behavior, 'black')
            ax.scatter(x_coords[-1], z_coords[-1], 
                      c=end_color, s=100, alpha=0.8)
    
    # Set labels and title
    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Z (mm)')
    ax.set_title(f'R_Hand 2D Trajectories - Z vs X (ending at {end_var})')
    
    # Get current axis limits and invert Z (Y-axis in 2D plot) by reversing limits
    xlims = ax.get_xlim()
    ylims = ax.get_ylim()  # This represents Z values
    
    # Manually invert Z axis by setting reversed Y limits
    ax.set_xlim(xlims)  # Keep X as is
    ax.set_ylim(ylims[1], ylims[0])  # Reverse Z axis (plotted on Y)
    
    # Handle bare mode - hide axes/grid and add coordinate arrows
    if bare:
        # Hide axes, labels, grid, and spines
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.set_title('')
        ax.grid(False)
        
        # Hide all spines
        for spine in ax.spines.values():
            spine.set_visible(False)
        
        # Add coordinate arrows at bottom left corner
        x_min, x_max = xlims
        y_min, y_max = ylims  # This represents Z values
        
        # Position arrows in bottom left corner with some margin
        margin_x = (x_max - x_min) * 0.1
        margin_y = (y_max - y_min) * 0.1  # Z margin
        
        arrow_x = x_min + margin_x
        arrow_y = y_max - margin_y  # Bottom in terms of Z (since Z is inverted)
        
        # Arrow length as fraction of axis range
        x_range = x_max - x_min
        y_range = y_max - y_min  # Z range
        arrow_length = min(x_range, y_range) * 0.15
        
        # X arrow (red) - horizontal
        ax.arrow(arrow_x, arrow_y, arrow_length, 0, head_width=arrow_length*0.1, 
                head_length=arrow_length*0.1, fc='red', ec='red', linewidth=3)
        ax.text(arrow_x + arrow_length * 1.3, arrow_y, 'X', color='red', fontsize=12, fontweight='bold', ha='center', va='center')
        
        # Z arrow (blue) - vertical pointing down (negative Z direction)
        ax.arrow(arrow_x, arrow_y, 0, -arrow_length, head_width=arrow_length*0.1, 
                head_length=arrow_length*0.1, fc='blue', ec='blue', linewidth=3)
        ax.text(arrow_x, arrow_y - arrow_length * 1.3, 'Z', color='blue', fontsize=12, fontweight='bold', ha='center', va='center')
        
        # Add individual scale bars for each axis (1mm each)
        scale_bar_length = 1  # 1 mm scale bar
        scale_offset = arrow_length * 2.0  # Distance from arrows
        
        # X-direction scale bar (red) - horizontal, parallel to X arrow
        scale_bar_x_pos = arrow_x + scale_offset
        ax.plot([scale_bar_x_pos, scale_bar_x_pos + scale_bar_length], [arrow_y, arrow_y], 
               color='red', linewidth=3)
        
        # Add end marks for X scale bar
        tick_length = arrow_length * 0.03
        ax.plot([scale_bar_x_pos, scale_bar_x_pos], [arrow_y - tick_length, arrow_y + tick_length], 
               color='red', linewidth=2)
        ax.plot([scale_bar_x_pos + scale_bar_length, scale_bar_x_pos + scale_bar_length], 
               [arrow_y - tick_length, arrow_y + tick_length], color='red', linewidth=2)
        
        # X scale bar label
        ax.text(scale_bar_x_pos + scale_bar_length/2, arrow_y + tick_length * 3, 
               '1mm X', ha='center', va='bottom', fontsize=9, fontweight='bold', color='red')
        
        # Z-direction scale bar (blue) - vertical, parallel to Z arrow
        scale_bar_z_pos = arrow_y - scale_offset
        ax.plot([arrow_x, arrow_x], [scale_bar_z_pos, scale_bar_z_pos - scale_bar_length], 
               color='blue', linewidth=3)
        
        # Add end marks for Z scale bar
        ax.plot([arrow_x - tick_length, arrow_x + tick_length], [scale_bar_z_pos, scale_bar_z_pos], 
               color='blue', linewidth=2)
        ax.plot([arrow_x - tick_length, arrow_x + tick_length], 
               [scale_bar_z_pos - scale_bar_length, scale_bar_z_pos - scale_bar_length], color='blue', linewidth=2)
        
        # Z scale bar label
        ax.text(arrow_x - tick_length * 3, scale_bar_z_pos - scale_bar_length/2, 
               '1mm Z', ha='right', va='center', fontsize=9, fontweight='bold', color='blue')
    
    # Add legend for behaviors (only if not bare mode)
    if not bare:
        behavior_legend_elements = [plt.Line2D([0], [0], marker='o', color='w', 
                                              markerfacecolor=color, markersize=10, label=behavior)
                                   for behavior, color in behavior_colors.items()]
        
        # Add legend for start frame colors
        if all_valid_start_frames:
            frame_legend_elements = []
            for i, start_frame in enumerate(unique_start_frames):
                label = f"Start: {start_frame}"
                frame_legend_elements.append(plt.Line2D([0], [0], color='gray', linewidth=3, label=label))
            
            # Create two legends
            behavior_legend = ax.legend(handles=behavior_legend_elements, loc='upper right', title='End Point (Behavior)')
            frame_legend = ax.legend(handles=frame_legend_elements, loc='upper left', title='Line Color (Start Frame)')
            ax.add_artist(behavior_legend)  # Keep both legends
        else:
            ax.legend(handles=behavior_legend_elements)
    
    # Add grid (only if not bare mode)
    if not bare:
        ax.grid(True, alpha=0.3)
    
    # Add interactive functionality
    if interactive:
        def on_click(event):
            """Handle mouse clicks to select/deselect trajectories"""
            if event.inaxes != ax or event.xdata is None or event.ydata is None:
                return
            
            # Find closest trajectory to click point
            min_dist = float('inf')
            closest_idx = -1
            
            for i, (line, traj_data) in enumerate(zip(line_objects, trajectory_data)):
                if line.get_visible():  # Only consider visible trajectories
                    x_coords, z_coords = traj_data['coords']
                    
                    # Transform trajectory points to display coordinates
                    points_2d = []
                    for x, z in zip(x_coords, z_coords):
                        point_display = ax.transData.transform([x, z])
                        points_2d.append(point_display)
                    
                    # Get click position in display coordinates
                    click_display = ax.transData.transform([event.xdata, event.ydata])
                    
                    # Calculate distance to each point in display coordinates
                    points_2d = np.array(points_2d)
                    distances = np.sqrt(np.sum((points_2d - click_display)**2, axis=1))
                    min_traj_dist = np.min(distances)
                    
                    if min_traj_dist < min_dist:
                        min_dist = min_traj_dist
                        closest_idx = i
            
            # Toggle selection if trajectory found within reasonable distance (in pixels)
            threshold = 100  # 100 pixels threshold for selection
            if closest_idx >= 0 and min_dist < threshold:
                if closest_idx in selected_trajectories:
                    # Deselect - change back to gray
                    selected_trajectories.remove(closest_idx)
                    line_objects[closest_idx].set_color('gray')
                    line_objects[closest_idx].set_linewidth(2)
                    # Remove text label for this trajectory
                    for txt in ax.texts[:]:
                        if hasattr(txt, 'trajectory_id') and txt.trajectory_id == closest_idx:
                            txt.remove()
                else:
                    # Select - highlight in red
                    selected_trajectories.add(closest_idx)
                    line_objects[closest_idx].set_color('red')
                    line_objects[closest_idx].set_linewidth(4)
                    # Add start frame text label at end point
                    traj_data = trajectory_data[closest_idx]
                    x_coords, z_coords = traj_data['coords']
                    start_frame = traj_data['init_frame']
                    txt = ax.text(x_coords[-1], z_coords[-1], f' {start_frame}', 
                                 fontsize=10, color='red', fontweight='bold')
                    txt.trajectory_id = closest_idx  # Store trajectory ID for removal
                
                plt.draw()
                print(f"Trajectory {closest_idx}: {'Selected' if closest_idx in selected_trajectories else 'Deselected'}")
            else:
                print(f"No trajectory found near click (closest distance: {min_dist:.1f} pixels)")
        
        def on_key(event):
            """Handle key presses for trajectory deletion"""
            if event.key == 'd' and selected_trajectories:
                # Delete selected trajectories
                for idx in sorted(selected_trajectories, reverse=True):
                    line_objects[idx].set_visible(False)
                    print(f"Deleted trajectory {idx}")
                
                selected_trajectories.clear()
                plt.draw()
                print(f"Deleted {len(selected_trajectories)} trajectories. Press 'r' to reset.")
            
            elif event.key == 'r':
                # Reset all trajectories to visible
                for line in line_objects:
                    line.set_visible(True)
                    line.set_color('gray')
                    line.set_linewidth(2)
                selected_trajectories.clear()
                plt.draw()
                print("Reset all trajectories to visible")
        
        # Connect event handlers
        fig.canvas.mpl_connect('button_press_event', on_click)
        fig.canvas.mpl_connect('key_press_event', on_key)
        
        # Add instructions
        if not bare:
            ax.text(0.02, 0.98, "Interactive Mode:\nClick: Select/Deselect trajectory\nD: Delete selected\nR: Reset all", 
                   transform=ax.transAxes, fontsize=10, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Save if directory provided
    if save_dir:
        save_path = os.path.join(save_dir, f'{filename_base}_2d_zx_trajectories_{end_var}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def main():
    """
    Example usage of the plotting functions.
    """
    # # Single session example
    data_path_mm = r"Z:\PHYS\ChristieLab\Data\ReachingData\CompressedData\20251105\christielab09\session004\20251105_christielab09_session004_filtered3D.h5"
    curated_path = r"C:\Users\reynoben\Documents\Curators\michelle-fixed-cam\20251105_christielab09_session004_michelle-fixed-cam.xlsx"
    save_dir = r"C:\Users\reynoben\Documents\Curators\michelle-fixed-cam"
    # # Single session example
    data_path_mm = r"Z:\PHYS\ChristieLab\Data\ReachingData\CompressedData\20251106\christielab09\session001\20251106_christielab09_session001_filtered3D.h5"
    curated_path = r"C:\Users\reynoben\Documents\Curators\michelle-fixed-cam\20251106_christielab09_session001_michelle-fixed-cam.xlsx"
    save_dir = r"C:\Users\reynoben\Documents\Curators\michelle-fixed-cam"
    # # Single session example
    data_path_mm = r"Z:\PHYS\ChristieLab\Data\ReachingData\CompressedData\20251105\christielab09\session006\20251105_christielab09_session006_filtered3D.h5"
    curated_path = r"C:\Users\reynoben\Documents\Curators\michelle-fixed-cam\20251105_christielab09_session006_michelle-fixed-cam.xlsx"
    save_dir = r"C:\Users\reynoben\Documents\Curators\michelle-fixed-cam"
    
    # Create plots for single session (with smoothing and interactive mode examples)
    plot_rhand_trajectory_3d(
        data_paths_mm=data_path_mm,
        curated_paths=curated_path,
        end_var='max',
        save_dir=save_dir,
        bare=True,
        interactive=True,  # Enable interactive mode
        smooth=True  # Enable smoothing
    )
    
    # plot_rhand_trajectory_3d(
    #     data_paths_mm=data_path_mm,
    #     curated_paths=curated_path,
    #     end_var='end',
    #     save_dir=save_dir,
    #     bare=False,  # Regular mode
    #     interactive=True,  # Enable interactive mode
    #     smooth=False  # No smoothing for comparison
    # )
    
    plot_rhand_trajectory_2d_zx(
        data_paths_mm=data_path_mm,
        curated_paths=curated_path,
        end_var='max',
        save_dir=save_dir,
        bare=True,
        interactive=True,  # Enable interactive mode
        smooth=True  # Enable smoothing
    )
    
    # plot_rhand_trajectory_2d_zx(
    #     data_paths_mm=data_path_mm,
    #     curated_paths=curated_path,
    #     end_var='end',
    #     save_dir=save_dir,
    #     bare=False,  # Regular mode
    #     interactive=True,  # Enable interactive mode
    #     smooth=False  # No smoothing for comparison
    # )
    
    # data_paths_mm = [
    #     r"Z:\PHYS\ChristieLab\Data\ReachingData\CompressedData\20251105\christielab09\session004\20251105_christielab09_session004_filtered3D.h5",
    #     r"Z:\PHYS\ChristieLab\Data\ReachingData\CompressedData\20251105\christielab09\session005\20251105_christielab09_session005_filtered3D.h5"
    # ]
    # curated_paths = [
    #     r"C:\Users\reynoben\Documents\Curators\michelle-fixed-cam\20251105_christielab09_session004_michelle-fixed-cam.xlsx",
    #     r"C:\Users\reynoben\Documents\Curators\michelle-fixed-cam\20251105_christielab09_session005_michelle-fixed-cam.xlsx"
    # ]
    
    # # Plot multiple sessions with custom tag
    # plot_rhand_trajectory_3d(
    #     data_paths_mm=data_paths_mm,
    #     curated_paths=curated_paths,
    #     end_var='max',
    #     save_dir=save_dir,
    #     tag='multi_session_comparison'
    # )
    

if __name__ == "__main__":
    main()