# Script to plot R_Hand trajectories for reach-training grant
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def plot_rhand_trajectory_3d(data_paths_mm, curated_paths, end_var='end', save_dir=None, tag=None, bare=False):
    """
    Plot individual R_Hand trajectories in 3D based on curated data indices.
    
    Parameters:
    - data_paths_mm: Path to HDF5 file or list of paths for multiple sessions
    - curated_paths: Path to Excel file or list of paths for multiple sessions
    - end_var: 'max' to stop at reachMax, 'end' to stop at reachEnd
    - save_dir: Directory to save the plot (optional)
    - tag: Custom tag for filename, if None uses session IDs
    - bare: If True, hide grid/axes and show coordinate arrows at origin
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
            
            # Plot trajectory line in gray
            ax.plot(x_coords, y_coords, z_coords, alpha=0.7, linewidth=2, color='gray')
            
            # Add colored circle at the end point based on behavior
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
    
    # Save if directory provided
    if save_dir:
        save_path = os.path.join(save_dir, f'{filename_base}_3d_trajectories_{end_var}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def plot_rhand_trajectory_2d_zx(data_paths_mm, curated_paths, end_var='end', save_dir=None, tag=None, bare=False):
    """
    Plot individual R_Hand trajectories in 2D (Z vs X) based on curated data indices.
    
    Parameters:
    - data_paths_mm: Path to HDF5 file or list of paths for multiple sessions
    - curated_paths: Path to Excel file or list of paths for multiple sessions
    - end_var: 'max' to stop at reachMax, 'end' to stop at reachEnd
    - save_dir: Directory to save the plot (optional)
    - tag: Custom tag for filename, if None uses session IDs
    - bare: If True, hide grid/axes and show coordinate arrows at origin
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
            
            # Plot trajectory line in gray
            ax.plot(x_coords, z_coords, alpha=0.7, linewidth=2, color='gray')
            
            # Add colored circle at the end point based on behavior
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
    
    # Create plots for single session (with bare mode examples)
    plot_rhand_trajectory_3d(
        data_paths_mm=data_path_mm,
        curated_paths=curated_path,
        end_var='max',
        save_dir=save_dir,
        bare=True
    )
    
    plot_rhand_trajectory_3d(
        data_paths_mm=data_path_mm,
        curated_paths=curated_path,
        end_var='end',
        save_dir=save_dir,
        bare=False  # Regular mode
    )
    
    plot_rhand_trajectory_2d_zx(
        data_paths_mm=data_path_mm,
        curated_paths=curated_path,
        end_var='max',
        save_dir=save_dir,
        bare=True
    )
    
    plot_rhand_trajectory_2d_zx(
        data_paths_mm=data_path_mm,
        curated_paths=curated_path,
        end_var='end',
        save_dir=save_dir,
        bare=False  # Regular mode
    )
    
    data_paths_mm = [
        r"Z:\PHYS\ChristieLab\Data\ReachingData\CompressedData\20251105\christielab09\session004\20251105_christielab09_session004_filtered3D.h5",
        r"Z:\PHYS\ChristieLab\Data\ReachingData\CompressedData\20251105\christielab09\session005\20251105_christielab09_session005_filtered3D.h5"
    ]
    curated_paths = [
        r"C:\Users\reynoben\Documents\Curators\michelle-fixed-cam\20251105_christielab09_session004_michelle-fixed-cam.xlsx",
        r"C:\Users\reynoben\Documents\Curators\michelle-fixed-cam\20251105_christielab09_session005_michelle-fixed-cam.xlsx"
    ]
    
    # Plot multiple sessions with custom tag
    plot_rhand_trajectory_3d(
        data_paths_mm=data_paths_mm,
        curated_paths=curated_paths,
        end_var='max',
        save_dir=save_dir,
        tag='multi_session_comparison'
    )
    

if __name__ == "__main__":
    main()