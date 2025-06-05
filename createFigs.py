# Optimized script to create figures for reach-training grant
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import proj3d
import cv2
from scipy.signal import savgol_filter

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
            trajectory = data[scorer]['Hand']['y'].values[init_idx:max_idx]
            trajectory = np.column_stack((trajectory, data[scorer]['Hand']['z'].values[init_idx:max_idx]))
        else:
            trajectory = data['Hand']['y_filt'].values[init_idx:max_idx]
            trajectory = np.column_stack((trajectory, data['Hand']['z_filt'].values[init_idx:max_idx]))
        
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
    """Plot 3D hand trajectories with hidden axes and orientation in legend."""
    succ_trajectories, fail_trajectories = data
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot success and fail trajectories with smoothing applied
    for traj in succ_trajectories:
        x = np.arange(len(traj))
        # Apply smoothing to both dimensions
        y_smooth = smooth_trajectory(traj[:, 0])
        z_smooth = smooth_trajectory(traj[:, 1])
        
        ax.plot(x, y_smooth, z_smooth, color='green', alpha=0.7, 
                label='Success' if 'Success' not in ax.get_legend_handles_labels()[1] else "")
                
        # Mark the initial hand position for the first trajectory
        if traj is succ_trajectories[0]:
            ax.scatter(x[0], y_smooth[0], z_smooth[0], color='blue', s=100, 
                      edgecolors='black', zorder=5, label='Hand Init')
            # Mark the max reach position
            ax.scatter(x[-1], y_smooth[-1], z_smooth[-1], color='orange', s=100, 
                      edgecolors='black', zorder=5, label='Hand Max')
    
    for traj in fail_trajectories:
        x = np.arange(len(traj))
        # Apply smoothing to both dimensions
        y_smooth = smooth_trajectory(traj[:, 0])
        z_smooth = smooth_trajectory(traj[:, 1])
        
        ax.plot(x, y_smooth, z_smooth, color='red', alpha=0.7, 
                label='Fail' if 'Fail' not in ax.get_legend_handles_labels()[1] else "")
                
        # Mark the initial hand position for the first trajectory
        if traj is fail_trajectories[0]:
            ax.scatter(x[0], y_smooth[0], z_smooth[0], color='blue', s=100, 
                      edgecolors='black', zorder=5)
            # Mark the max reach position 
            ax.scatter(x[-1], y_smooth[-1], z_smooth[-1], color='orange', s=100, 
                      edgecolors='black', zorder=5)
    
    # Hide axes and add orientation indicators in legend
    ax.set_axis_off()
    ax.plot([0, 1], [0, 0], [0, 0], 'r-', alpha=0.7, label='X: Time (frames)')
    ax.plot([0, 0], [0, 1], [0, 0], 'g-', alpha=0.7, label='Y: Y position')
    ax.plot([0, 0], [0, 0], [0, 1], 'b-', alpha=0.7, label='Z: Z position')
    
    ax.view_init(elev=30, azim=45)
    ax.legend(loc='upper right')
    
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
