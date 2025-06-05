# Optimized script to create figures for reach-training grant
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import proj3d
import cv2
from scipy.signal import savgol_filter
from matplotlib.lines import Line2D

def extract_indices(curated_path, reachndx=6):
    """Extract frame indices from the curated data file."""
    curated_data = pd.read_excel(curated_path)
    row = curated_data.iloc[reachndx]
    return {
        'init': int(row['reachInit']),
        'max': int(row['reachMax']),
        'end': int(row['reachEnd'])
    }

def get_trajectory_points(data, indices, is_dlc=False, scorer=None):
    """Extract trajectory points for a given set of indices."""
    if is_dlc:
        # Get the hand trajectory using likelihood-based selection
        all_categories = ['SdH_Flat', 'SdH_Spread', 'SdH_Grab', 'FtH_Reach', 'FtH_Grasp']
        likelihood_array = np.array([data[scorer][cat]['likelihood'].values for cat in all_categories]).T
        x_array = np.array([data[scorer][cat]['x'].values for cat in all_categories]).T
        y_array = np.array([data[scorer][cat]['y'].values for cat in all_categories]).T
        
        col_index = np.argmax(likelihood_array, axis=1)
        row_index = np.arange(len(data))
        x2keep = x_array[row_index, col_index]
        y2keep = y_array[row_index, col_index]
        
        # Create point dictionaries
        hand = {
            'x': {'init': x2keep[indices['init']], 'max': x2keep[indices['max']], 'end': x2keep[indices['end']]},
            'y': {'init': y2keep[indices['init']], 'max': y2keep[indices['max']], 'end': y2keep[indices['end']]},
            'full_x': {
                'init_to_max': x2keep[indices['init']:indices['max']+1],
                'max_to_end': x2keep[indices['max']:indices['end']+1],
                'full': x2keep[indices['init']:indices['end']+1]
            },
            'full_y': {
                'init_to_max': y2keep[indices['init']:indices['max']+1],
                'max_to_end': y2keep[indices['max']:indices['end']+1],
                'full': y2keep[indices['init']:indices['end']+1]
            }
        }
        
        pellet = {
            'x': {
                'init': data[scorer]['Pellet']['x'].values[indices['init']],
                'max': data[scorer]['Pellet']['x'].values[indices['max']],
                'end': data[scorer]['Pellet']['x'].values[indices['end']]
            },
            'y': {
                'init': data[scorer]['Pellet']['y'].values[indices['init']],
                'max': data[scorer]['Pellet']['y'].values[indices['max']],
                'end': data[scorer]['Pellet']['y'].values[indices['end']]
            },
            'full_x': {
                'init_to_max': data[scorer]['Pellet']['x'].values[indices['init']:indices['max']+1],
                'max_to_end': data[scorer]['Pellet']['x'].values[indices['max']:indices['end']+1],
                'full': data[scorer]['Pellet']['x'].values[indices['init']:indices['end']+1]
            },
            'full_y': {
                'init_to_max': data[scorer]['Pellet']['y'].values[indices['init']:indices['max']+1],
                'max_to_end': data[scorer]['Pellet']['y'].values[indices['max']:indices['end']+1],
                'full': data[scorer]['Pellet']['y'].values[indices['init']:indices['end']+1]
            }
        }
    else:
        # For regular (non-DLC) format
        hand = {
            'x': {
                'init': data['Hand']['y_filt'].values[indices['init']],
                'max': data['Hand']['y_filt'].values[indices['max']],
                'end': data['Hand']['y_filt'].values[indices['end']]
            },
            'y': {
                'init': data['Hand']['z_filt'].values[indices['init']],
                'max': data['Hand']['z_filt'].values[indices['max']],
                'end': data['Hand']['z_filt'].values[indices['end']]
            }
        }
        
        pellet = {
            'x': {
                'init': data['Pellet']['y_filt'].values[indices['init']],
                'max': data['Pellet']['y_filt'].values[indices['max']],
                'end': data['Pellet']['y_filt'].values[indices['end']]
            },
            'y': {
                'init': data['Pellet']['z_filt'].values[indices['init']],
                'max': data['Pellet']['z_filt'].values[indices['max']],
                'end': data['Pellet']['z_filt'].values[indices['end']]
            }
        }
    
    return hand, pellet

def get_3d_trajectories(data, curated_path, is_dlc=False, scorer=None):
    """Extract 3D trajectories for successful and failed reaches."""
    curated_data = pd.read_excel(curated_path)
    succ_trajectories = []
    fail_trajectories = []
    
    for _, row in curated_data.iterrows():
        if row['behaviors'] not in ['grabbed', 'dropped']:
            continue
        
        init_idx = row['reachInit']
        max_idx = row['reachMax']
        
        if is_dlc:
            # Get x, y, z coordinates
            x_coords = data[scorer]['Hand']['x'].values[init_idx:max_idx]
            y_coords = data[scorer]['Hand']['y'].values[init_idx:max_idx]
            z_coords = data[scorer]['Hand']['z'].values[init_idx:max_idx]
            # Stack into a single array
            trajectory = np.column_stack((x_coords, y_coords, z_coords))
        else:
            # Get x, y, z coordinates
            x_coords = data['Hand']['x_filt'].values[init_idx:max_idx]
            y_coords = data['Hand']['y_filt'].values[init_idx:max_idx]
            z_coords = data['Hand']['z_filt'].values[init_idx:max_idx]
            # Stack into a single array
            trajectory = np.column_stack((x_coords, y_coords, z_coords))
        
        if row['behaviors'] == 'grabbed':
            succ_trajectories.append(trajectory)
        else:  # 'dropped'
            fail_trajectories.append(trajectory)
    
    return succ_trajectories, fail_trajectories

def smooth_trajectory(trajectory, window_length=11, polyorder=3):
    """Apply Savitzky-Golay filter to smooth trajectories.
    
    Args:
        trajectory: Array of trajectory points to smooth
        window_length: Length of the filter window (must be odd number)
        polyorder: Order of the polynomial used for filtering
        
    Returns:
        Smoothed trajectory data
    """
    # Ensure window length is odd
    if window_length % 2 == 0:
        window_length += 1
    
    # Check if we have enough points to apply the filter
    if len(trajectory) < window_length:
        # If trajectory is too short, use a smaller window or return original
        if len(trajectory) > 3:
            window_length = len(trajectory) - 2 if len(trajectory) % 2 == 1 else len(trajectory) - 1
            polyorder = min(polyorder, window_length - 1)
            return savgol_filter(trajectory, window_length, polyorder)
        return trajectory
    
    return savgol_filter(trajectory, window_length, polyorder)

def plot_3d_hand_trajectories(data, save_path):
    """Plot 3D hand trajectories with visible axes and consistent line colors."""
    succ_trajectories, fail_trajectories = data
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Create custom legend handles for start, success end, and fail end points
    legend_handles = [
        Line2D([0], [0], marker='o', color='w', label='Start Point',
               markerfacecolor='blue', markersize=8, markeredgecolor='black'),
        Line2D([0], [0], marker='o', color='w', label='Success End Point',
               markerfacecolor='green', markersize=8, markeredgecolor='black'),
        Line2D([0], [0], marker='o', color='w', label='Fail End Point',
               markerfacecolor='red', markersize=8, markeredgecolor='black')
    ]
    
    def plot_trajectories(ax, trajectories, start_color, end_color, end_label_color):
        """
        Plot a list of 3D trajectories on the given axes, marking start and end points with labels.
        """
        for tndx, traj in enumerate(trajectories):
            x_values, y_values, z_values = traj[:, 0], traj[:, 1], traj[:, 2]
            x_smooth = smooth_trajectory(x_values)
            y_smooth = smooth_trajectory(y_values)
            z_smooth = smooth_trajectory(z_values)
            ax.plot(x_smooth, y_smooth, z_smooth, color='gray', alpha=0.7)
            # Start point
            ax.scatter(x_smooth[0], y_smooth[0], z_smooth[0], color=start_color, s=30, zorder=5)
            # End point
            ax.scatter(x_smooth[-1], y_smooth[-1], z_smooth[-1], color=end_color, s=30, zorder=5)
            ax.text(x_smooth[-1], y_smooth[-1], z_smooth[-1],
                    f'{tndx}',
                    size=12, zorder=6, color=end_label_color, ha='right', va='top')

    # Plot success trajectories (end: green)
    plot_trajectories(ax, succ_trajectories, start_color='blue', end_color='green', end_label_color='green')
    # Plot fail trajectories (end: red)
    plot_trajectories(ax, fail_trajectories, start_color='blue', end_color='red', end_label_color='red')
    
    # Set visible axes and labels
    ax.set_xlabel('X position')
    ax.set_ylabel('Y position')
    ax.set_zlabel('Z position')
    #invert z-axis to match the original code's orientation
    ax.set_zlim(ax.get_zlim()[::-1])
    # View angle to be lower and more towards y-position
    ax.view_init(elev=0, azim=15)
    
    #add legend handles to the plot
    ax.legend(handles=legend_handles, loc='upper left', fontsize=10)
    
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_reach_trajectories_with_video(hand, pellet, indices, video_path, save_path):
    """Plot reach trajectories overlaid on video frames with specific requirements for each subplot."""
    phases = ['init', 'max', 'end']
    colors = ['blue', 'orange', 'green']
    labels = ['Init', 'Max', 'End']
    
    # Create figure layout
    fig = plt.figure(figsize=(18, 7))
    gs = fig.add_gridspec(2, 3, height_ratios=[20, 1])
    axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
    legend_ax = fig.add_subplot(gs[1, :])
    legend_ax.axis('off')
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return
    
    handles, labels_list = [], []
    
    # Process each phase/subplot
    for i, phase in enumerate(phases):
        ax = axs[i]
        idx = indices[phase]
        
        # Get and display video frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            print(f"Warning: Could not read frame {idx} for phase {phase}")
            ax.set_title(f"Frame {idx} not found")
            ax.axis('off')
            continue
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ax.imshow(frame_rgb)
        
        # For all plots: Always show hand position at init
        init_hand = ax.scatter(hand['x']['init'], hand['y']['init'], 
                         color=colors[0], s=100, edgecolors='black', zorder=4)
        
        if i == 0:
            # Plot 1: Add pellet and hand positions
            pellet_point = ax.scatter(pellet['x']['init'], pellet['y']['init'], 
                                     color='red', s=100, edgecolors='black', zorder=3, marker='*')
            
            # Add to legend only once
            if i == 0:
                handles.append(pellet_point)
                labels_list.append('Pellet')
                handles.append(init_hand)
                labels_list.append(f'Hand {labels[0]}')
            
        # Plot 2: Trajectory from init to max, positions at max
        elif i == 1:
            # Apply smoothing to trajectory
            x_smooth = smooth_trajectory(hand['full_x']['init_to_max'])
            y_smooth = smooth_trajectory(hand['full_y']['init_to_max'])
            
            traj_line = ax.plot(x_smooth, y_smooth, 
                               color='cyan', linewidth=2, zorder=2)
            
            if 'Hand Trajectory' not in labels_list:
                handles.append(traj_line[0])
                labels_list.append('Hand Trajectory')
            
            ax.scatter(pellet['x']['max'], pellet['y']['max'], 
                      color='red', s=100, edgecolors='black', zorder=3, marker='*')
            
            # Also show hand at max for this plot
            max_hand = ax.scatter(hand['x']['max'], hand['y']['max'], 
                               color=colors[1], s=100, edgecolors='black', zorder=4)
            handles.append(max_hand)
            labels_list.append(f'Hand {labels[1]}')
            
        # Plot 3: Trajectory from init to end, positions at end
        elif i == 2:
            # Apply smoothing to trajectory
            x_smooth = smooth_trajectory(hand['full_x']['full'])
            y_smooth = smooth_trajectory(hand['full_y']['full'])
            
            ax.plot(x_smooth, y_smooth, 
                   color='cyan', linewidth=2, zorder=2)
            
            ax.scatter(pellet['x']['end'], pellet['y']['end'], 
                      color='red', s=100, edgecolors='black', zorder=3, marker='*')
            # Also show hand at max for this plot
            max_hand = ax.scatter(hand['x']['max'], hand['y']['max'], 
                               color=colors[1], s=100, edgecolors='black', zorder=4)
            
            hand_point = ax.scatter(hand['x']['end'], hand['y']['end'], 
                                   color=colors[2], s=100, edgecolors='black', zorder=4)
            
            if f'Hand {labels[2]}' not in labels_list:
                handles.append(hand_point)
                labels_list.append(f'Hand {labels[2]}')
        
        ax.set_title(f'Reach {labels[i]} (Frame {idx})')
        ax.axis('off')
    
    # Add the combined legend
    legend_ax.legend(handles, labels_list, loc='center', ncol=len(handles), fontsize=12)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    cap.release()

def main():
    # File paths
    vid_path = r"Z:\PHYS\ChristieLab\Data\MSP_Z\Reach_Training\2023\20230913\christie2P\session007\20230913_christie2P_session007_sideCam-0000_264.mp4"
    data_path_mm = r"Z:\PHYS\ChristieLab\Data\MSP_Z\Reach_Training\2023\20230913\christie2P\session007\20230913_christie2P_session007_filt_data.h5"
    data_path_pixels = r"Z:\PHYS\ChristieLab\Data\MSP_Z\Reach_Training\2023\20230913\christie2P\session007\20230913_christie2P_session007_sideCam-0000_264DLC_resnet50_Reach2PDec5shuffle1_1030000.h5"
    curated_path = r"C:\Users\reynoben\Documents\Curators\ChristieGrantFigures\20230913_christie2P_session007_ChristieGrantFigures.xlsx"
    save_path = r"Z:\PHYS\ChristieLab\Data\BR\Lab-Projects\ChristieGrant_Figs"
    
    vid_path = r"Z:\PHYS\ChristieLab\Data\MSP_Z\Reach_Training\2024\20241010\christie2P\session001\20241010_christie2P_session001_sideCam-0000.mp4"
    data_path_mm = r"Z:\PHYS\ChristieLab\Data\MSP_Z\Reach_Training\2024\20241010\christie2P\session001\20241010_christie2P_session001_filt_data.h5"
    data_path_pixels = r"Z:\PHYS\ChristieLab\Data\MSP_Z\Reach_Training\2024\20241010\christie2P\session001\20241010_christie2P_session001_sideCam-0000DLC_resnet50_Sole_Oct2024Oct14shuffle1_1030000.h5"
    curated_path = r"C:\Users\reynoben\Documents\Curators\ChristieGrantFigures\20241010_christie2P_session001_ChristieGrantFigures.xlsx"
    
    vid_path = r"Z:\PHYS\ChristieLab\Data\MSP_Z\Reach_Training\2024\20241021\christie2P\session003\20241021_christie2P_session003_sideCam-0000.mp4"
    data_path_mm = r"Z:\PHYS\ChristieLab\Data\MSP_Z\Reach_Training\2024\20241021\christie2P\session003\20241021_christie2P_session003_filt_data.h5"
    data_path_pixels = r"Z:\PHYS\ChristieLab\Data\MSP_Z\Reach_Training\2024\20241021\christie2P\session003\20241021_christie2P_session003_sideCam-0000DLC_resnet50_Sole_Oct2024Oct14shuffle1_1030000.h5"
    curated_path = r"C:\Users\reynoben\Documents\Curators\ChristieGrantFigures\20241021_christie2P_session003_ChristieGrantFigures.xlsx"
    
    # Extract indices from curated data
    indices = extract_indices(curated_path)
    
    # Process 3D plot data (mm data)
    data_mm = pd.read_hdf(data_path_mm)
    is_dlc_mm = 'DLC' in data_path_mm
    scorer_mm = data_mm.columns.levels[0][0] if is_dlc_mm else None
    succ_trajectories, fail_trajectories = get_3d_trajectories(data_mm, curated_path, is_dlc_mm, scorer_mm)
    
    # Process video overlay data (pixel data)
    data_pixels = pd.read_hdf(data_path_pixels)
    is_dlc_pixels = 'DLC' in data_path_pixels
    scorer_pixels = data_pixels.columns.levels[0][0] if is_dlc_pixels else None
    hand, pellet = get_trajectory_points(data_pixels, indices, is_dlc_pixels, scorer_pixels)
    
    # Create plots
    plot_3d_hand_trajectories([succ_trajectories, fail_trajectories], 
                              os.path.join(save_path, '3d_successful_reaches.png'))
    
    plot_reach_trajectories_with_video(hand, pellet, indices, vid_path,
                                      os.path.join(save_path, 'reach_trajectories_video.png'))

if __name__ == "__main__":
    main()
