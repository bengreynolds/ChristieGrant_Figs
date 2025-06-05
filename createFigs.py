#build a script to create figures for reach-training grant

import os
import sys
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import proj3d
import pandas as pd
import cv2

#function to extract trajectories from data files, using curated data under columns 'reachInit', 'reachMax', and 'reachEnd'
# as frame/df indices for hand trajectories

def extract_trajectories(data_path, curated_path, type='threefig', reachndx = 1):
    """
    Extracts hand trajectories from the data file based on curated indices.

    Parameters:
    - data_path: Path to the data file.
    - curated_path: Path to the curated data file.
    - type: Type of extraction ('threefig' or '3d')
    - reachndx: Index of the reach to extract

    Returns:
    - List of dictionaries containing 'init', 'max', and 'end' trajectories.
    """
    # Load the data
    data = pd.read_hdf(data_path)
    
    # Check if this is a DLC file (pixels) or processed file (mm)
    is_dlc_file = False
    if 'DLC' in data_path:
        is_dlc_file = True
        # Get the scorer name from the data (first level of MultiIndex)
        scorer = data.columns.levels[0][0]  # Usually 'DLC_resnet50_Reach2PDec5'
    
    # Load the curated indices
    curated_data = pd.read_excel(curated_path)
    if type == 'threefig':
        # Find the row corresponding to the specified reachndx
        row = curated_data.iloc[reachndx]

        init_idx = row['reachInit']
        max_idx = row['reachMax']
        end_idx = row['reachEnd']
    

        if is_dlc_file:
            # DLC format: data[scorer][bodypart][coordinate]
            bpInDf = data.columns.get_level_values(1)
            all_categories = ['SdH_Flat', 'SdH_Spread', 'SdH_Grab', 'FtH_Reach', 'FtH_Grasp']
            likelihood_array = np.empty((len(data), len(all_categories)), dtype=np.float64)
            y_array = np.empty((len(data), len(all_categories)), dtype=np.float64)
            x_array = np.empty((len(data), len(all_categories)), dtype=np.float64)
            for cndx, cat in enumerate(all_categories):
                likelihood_array[:,cndx] = data[scorer][cat]['likelihood'].values
                x_array[:,cndx] = data[scorer][cat]['x'].values
                y_array[:,cndx] = data[scorer][cat]['y'].values
            col_index = np.argmax(likelihood_array, axis=1)
            row_index = np.arange(len(data))
            p2keep = likelihood_array[row_index, col_index]
            x2keep = x_array[row_index, col_index]
            y2keep = y_array[row_index, col_index]
            trajectoryy = {
                'init': x2keep[init_idx],
                'max': x2keep[max_idx],
                'end': x2keep[end_idx]
            }
            trajectoryz = {
                'init': y2keep[init_idx],
                'max': y2keep[max_idx],
                'end': y2keep[end_idx]
            }
            pellet_trajectoryy = {
                'init': data[scorer]['Pellet']['x'].values[init_idx],
                'max': data[scorer]['Pellet']['x'].values[max_idx],
                'end': data[scorer]['Pellet']['x'].values[end_idx]
            }
            pellet_trajectoryz = {
                'init': data[scorer]['Pellet']['y'].values[init_idx],
                'max': data[scorer]['Pellet']['y'].values[max_idx],
                'end': data[scorer]['Pellet']['y'].values[end_idx]
            }
            
            # Also create full trajectory arrays for more complex line plotting
            pellet_full_trajectory_y = {
                'init_to_max': data[scorer]['Pellet']['x'].values[init_idx:max_idx+1],
                'max_to_end': data[scorer]['Pellet']['x'].values[max_idx:end_idx+1],
                'full': data[scorer]['Pellet']['x'].values[init_idx:end_idx+1]
            }
            pellet_full_trajectory_z = {
                'init_to_max': data[scorer]['Pellet']['y'].values[init_idx:max_idx+1],
                'max_to_end': data[scorer]['Pellet']['y'].values[max_idx:end_idx+1],
                'full': data[scorer]['Pellet']['y'].values[init_idx:end_idx+1]
            }
            
            # Create the same structure for hand trajectories
            hand_full_trajectory_y = {
                'init_to_max': x2keep[init_idx:max_idx+1],
                'max_to_end': x2keep[max_idx:end_idx+1],
                'full': x2keep[init_idx:end_idx+1]
            }
            hand_full_trajectory_z = {
                'init_to_max': y2keep[init_idx:max_idx+1],
                'max_to_end': y2keep[max_idx:end_idx+1],
                'full': y2keep[init_idx:end_idx+1]
            }
              
        else:
            # Regular format: data[bodypart][coordinate]
            trajectoryy = {
                'init': data['Hand']['y_filt'].values[init_idx],
                'max': data['Hand']['y_filt'].values[max_idx],
                'end': data['Hand']['y_filt'].values[end_idx]
            }
            trajectoryz = {
                'init': data['Hand']['z_filt'].values[init_idx],
                'max': data['Hand']['z_filt'].values[max_idx],
                'end': data['Hand']['z_filt'].values[end_idx]
            }
            pellet_trajectoryy = {
                'init': data['Pellet']['y_filt'].values[init_idx],
                'max': data['Pellet']['y_filt'].values[max_idx],
                'end': data['Pellet']['y_filt'].values[end_idx]
            }
            pellet_trajectoryz = {
                'init': data['Pellet']['z_filt'].values[init_idx],
                'max': data['Pellet']['z_filt'].values[max_idx],
                'end': data['Pellet']['z_filt'].values[end_idx]
            }

        frame_indices = {
            'init': init_idx,
            'max': max_idx,
            'end': end_idx
        }

        return [trajectoryy, trajectoryz, pellet_trajectoryy, pellet_trajectoryz, frame_indices]
    
    elif type == '3d':
        succ_trajectories = []
        fail_trajectories = []

        for index, row in curated_data.iterrows():
            # Only consider rows with 'grabbed' or 'dropped' behaviors
            if row['behaviors'] not in ['grabbed', 'dropped']:
                continue
            init_idx = row['reachInit']
            max_idx = row['reachMax']

            if is_dlc_file:
                # Extract trajectory from init to max (exclusive of max)
                trajectory = data[scorer]['Hand']['y'].values[init_idx:max_idx]
                trajectory = np.column_stack((trajectory, data[scorer]['Hand']['z'].values[init_idx:max_idx]))
            else:
                # Extract trajectory from init to max (exclusive of max)
                trajectory = data['Hand']['y_filt'].values[init_idx:max_idx]
                trajectory = np.column_stack((trajectory, data['Hand']['z_filt'].values[init_idx:max_idx]))

            if row['behaviors'] == 'grabbed':
                succ_trajectories.append(trajectory)
            elif row['behaviors'] == 'dropped':
                fail_trajectories.append(trajectory)

        return [succ_trajectories, fail_trajectories]


# #create function to create a 3 figures one with reach init, one at reach max, one at reach end (hand trajectories plotted, and hand and pellet labeled for all) 
# def plot_reach_trajectories(data, save_path):
#     """
#     Plots hand positions at reach init, max, and end for a single trial.
#     Hand trajectory is shown across all figures with a single legend below.

#     Parameters:
#     - data: List containing trajectory data
#     - save_path: Path to save the figures.
#     """
#     # Create a figure with a bit more space at the bottom for the legend
#     fig = plt.figure(figsize=(15, 6))
#     gs = fig.add_gridspec(2, 3, height_ratios=[20, 1])
#     axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
#     legend_ax = fig.add_subplot(gs[1, :])
#     legend_ax.axis('off')  # Hide the legend axis
    
#     phases = ['init', 'max', 'end']
#     colors = ['blue', 'orange', 'green']
#     labels = ['Init', 'Max', 'End']

#     # Extract data
#     trajectoryy, trajectoryz, pellet_trajectoryy, pellet_trajectoryz, frame_indices = data
    
#     # Collect all hand points for trajectory
#     hand_points = [(trajectoryy[ph], trajectoryz[ph]) for ph in phases]
    
#     # Create empty handles and labels for the combined legend
#     handles, labels_list = [], []

#     for i, phase in enumerate(phases):
#         ax = axs[i]
#         y = trajectoryy[phase]
#         z = trajectoryz[phase]
        
#         # Plot hand point
#         h = ax.scatter(y, z, color=colors[i], s=100, zorder=3)
        
#         # Add this handle and label to our collection
#         handles.append(h)
#         labels_list.append(f'Hand {labels[i]}')
        
#         # Draw full hand trajectory on all plots
#         traj_line = ax.plot([pt[0] for pt in hand_points], [pt[1] for pt in hand_points], 
#                            color='cyan', linewidth=2, zorder=2)
        
#         # Add trajectory to legend only on the first plot
#         if i == 0:
#             handles.append(traj_line[0])
#             labels_list.append('Hand Trajectory')
        
#         ax.set_title(f'Reach {phase.capitalize()}')
#         ax.axis('off')  # Hide the axes

#     # Add the combined legend below all plots
#     legend_ax.legend(handles, labels_list, loc='center', ncol=len(handles), fontsize=12)

#     plt.tight_layout()
#     plt.savefig(save_path)
#     plt.close()
    
#function to create 3D plot of hand trajectories for all reaches within a session
def plot_3d_hand_trajectories(data, save_path):
    """
    Plots 3D hand trajectories for successful and failed reaches.
    No visible axes, only orientation shown in legend.

    Parameters:
    - data: [succ_trajectories, fail_trajectories], each a list of 2D arrays (N x 2: y, z)
    - save_path: Path to save the figure.
    """
    succ_trajectories, fail_trajectories = data
    
    # Create a 3D figure
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot trajectories in 3D
    # Since our data is 2D (y, z), we'll add a fake x dimension for 3D visualization
    for traj in succ_trajectories:
        # Create a synthetic x dimension as the index (trajectory progression)
        x = np.arange(len(traj))
        ax.plot(x, traj[:, 0], traj[:, 1], color='green', alpha=0.7, 
                label='Success' if 'Success' not in ax.get_legend_handles_labels()[1] else "")
    
    for traj in fail_trajectories:
        x = np.arange(len(traj))
        ax.plot(x, traj[:, 0], traj[:, 1], color='red', alpha=0.7, 
                label='Fail' if 'Fail' not in ax.get_legend_handles_labels()[1] else "")

    # Hide all axes
    ax.set_axis_off()
    
    # Add an orientation indicator in the legend instead
    # Create dummy plots for the legend
    x_dummy = ax.plot([0, 1], [0, 0], [0, 0], 'r-', alpha=0.7, label='X: Time (frames)')
    y_dummy = ax.plot([0, 0], [0, 1], [0, 0], 'g-', alpha=0.7, label='Y: Y position')
    z_dummy = ax.plot([0, 0], [0, 0], [0, 1], 'b-', alpha=0.7, label='Z: Z position')
    
    # Set the viewing angle
    ax.view_init(elev=30, azim=45)
    
    # Add legend with orientation info
    ax.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_reach_trajectories_with_video(hand_y, hand_z, pellet_y, pellet_z, frame_indices, video_path, save_path, hand_full_y, hand_full_z, pellet_full_y, pellet_full_z):
    """
    Plots hand positions with specific requirements for each plot:
    Plot 1: No trajectory, only pellet and hand label at init index
    Plot 2: Trajectory from init to max, with pellet/hand positions at max index
    Plot 3: Trajectory from init to end, with pellet/hand positions at end index
    
    Video frames are shown as the background, axes are hidden.
    A single legend is displayed below all figures.
    """
    phases = ['init', 'max', 'end']
    colors = ['blue', 'orange', 'green']
    labels = ['Init', 'Max', 'End']
    
    # Create a figure with a bit more space at the bottom for the legend
    fig = plt.figure(figsize=(18, 7))
    gs = fig.add_gridspec(2, 3, height_ratios=[20, 1])
    axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
    legend_ax = fig.add_subplot(gs[1, :])
    legend_ax.axis('off')  # Hide the legend axis
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return
    
    # Create empty handles and labels for the combined legend
    handles, labels_list = [], []

    for i, phase in enumerate(phases):
        ax = axs[i]
        idx = int(frame_indices[phase])
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            print(f"Warning: Could not read frame {idx} for phase {phase}")
            ax.set_title(f"Frame {idx} not found")
            ax.axis('off')
            continue
            
        # Convert BGR to RGB for matplotlib
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Display frame
        ax.imshow(frame_rgb)
        
        # Plot 1: No trajectory, only init positions
        if i == 0:
            # Add pellet at init position
            pellet_init = ax.scatter(pellet_y['init'], pellet_z['init'], color='red', s=100,
                                    edgecolors='black', zorder=3, marker='*')
            # Add hand at init position
            hand_init = ax.scatter(hand_y['init'], hand_z['init'], color=colors[0], s=100, 
                                  edgecolors='black', zorder=4)
            
            # Add to legend
            handles.append(pellet_init)
            labels_list.append('Pellet')
            handles.append(hand_init)
            labels_list.append(f'Hand {labels[0]}')
            
        # Plot 2: Trajectory from init to max, positions at max
        elif i == 1:
            # Draw trajectory from init to max
            traj_line = ax.plot(hand_full_y['init_to_max'], hand_full_z['init_to_max'], 
                               color='cyan', linewidth=2, zorder=2)
            handles.append(traj_line[0])
            labels_list.append('Hand Trajectory (Init to Max)')
            
            # Add pellet at max position
            pellet_max = ax.scatter(pellet_y['max'], pellet_z['max'], color='red', s=100,
                                   edgecolors='black', zorder=3, marker='*')
            
            # Add hand at max position
            hand_max = ax.scatter(hand_y['max'], hand_z['max'], color=colors[1], s=100, 
                                 edgecolors='black', zorder=4)
            
            handles.append(hand_max)
            labels_list.append(f'Hand {labels[1]}')
            
        # Plot 3: Trajectory from init to end, positions at end
        elif i == 2:
            # Draw trajectory from init to end
            traj_line = ax.plot(hand_full_y['full'], hand_full_z['full'], 
                               color='cyan', linewidth=2, zorder=2)
            
            # Add pellet at end position
            pellet_end = ax.scatter(pellet_y['end'], pellet_z['end'], color='red', s=100,
                                   edgecolors='black', zorder=3, marker='*')
            
            # Add hand at end position
            hand_end = ax.scatter(hand_y['end'], hand_z['end'], color=colors[2], s=100, 
                                 edgecolors='black', zorder=4)
            
            handles.append(hand_end)
            labels_list.append(f'Hand {labels[2]}')
        
        ax.set_title(f'Reach {labels[i]} (Frame {idx})')
        ax.axis('off')  # Hide axes for clean overlay

    # Add the combined legend below all plots
    legend_ax.legend(handles, labels_list, loc='center', ncol=len(handles), fontsize=12)

    plt.tight_layout()
    # Save with high DPI to ensure quality
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    cap.release()


#initialize path to vid, data, and save directories
vid_path = r"Z:\PHYS\ChristieLab\Data\MSP_Z\Reach_Training\2023\20230913\christie2P\session007\20230913_christie2P_session007_sideCam-0000_264.mp4"
data_path_mm = r"Z:\PHYS\ChristieLab\Data\MSP_Z\Reach_Training\2023\20230913\christie2P\session007\20230913_christie2P_session007_filt_data.h5"
data_path_pixels = r"Z:\PHYS\ChristieLab\Data\MSP_Z\Reach_Training\2023\20230913\christie2P\session007\20230913_christie2P_session007_sideCam-0000_264DLC_resnet50_Reach2PDec5shuffle1_1030000.h5"
curated_path = r"C:\Users\reynoben\Documents\Curators\ChristieGrantFigures\20230913_christie2P_session007_ChristieGrantFigures.xlsx"
save_path = r"Z:\PHYS\ChristieLab\Data\BR\Lab-Projects\ChristieGrant_Figs"

# Extract trajectories - using data_path_mm for 3D plots
succ_fail_trajectories = extract_trajectories(data_path_mm, curated_path, type='3d')

# Extract trajectories - using data_path_pixels for video overlay
threefig_trajectory_pixels = extract_trajectories(data_path_pixels, curated_path, type='threefig')

# Extract components from threefig_trajectory_pixels for the video overlay plot
hand_y, hand_z, pellet_y, pellet_z, frame_indices = threefig_trajectory_pixels

# Create full trajectory arrays directly from data
data = pd.read_hdf(data_path_pixels)
scorer = data.columns.levels[0][0]  # Get scorer name
init_idx = frame_indices['init']
max_idx = frame_indices['max']
end_idx = frame_indices['end']

# Extract hand trajectory data
bpInDf = data.columns.get_level_values(1)
all_categories = ['SdH_Flat', 'SdH_Spread', 'SdH_Grab', 'FtH_Reach', 'FtH_Grasp']
likelihood_array = np.empty((len(data), len(all_categories)), dtype=np.float64)
y_array = np.empty((len(data), len(all_categories)), dtype=np.float64)
x_array = np.empty((len(data), len(all_categories)), dtype=np.float64)
for cndx, cat in enumerate(all_categories):
    likelihood_array[:,cndx] = data[scorer][cat]['likelihood'].values
    x_array[:,cndx] = data[scorer][cat]['x'].values
    y_array[:,cndx] = data[scorer][cat]['y'].values
col_index = np.argmax(likelihood_array, axis=1)
row_index = np.arange(len(data))
x2keep = x_array[row_index, col_index]
y2keep = y_array[row_index, col_index]

# Create the hand full trajectory dictionaries
hand_full_trajectory_y = {
    'init_to_max': x2keep[init_idx:max_idx+1],
    'max_to_end': x2keep[max_idx:end_idx+1],
    'full': x2keep[init_idx:end_idx+1]
}
hand_full_trajectory_z = {
    'init_to_max': y2keep[init_idx:max_idx+1],
    'max_to_end': y2keep[max_idx:end_idx+1],
    'full': y2keep[init_idx:end_idx+1]
}

# Create the pellet full trajectory dictionaries
pellet_full_trajectory_y = {
    'init_to_max': data[scorer]['Pellet']['x'].values[init_idx:max_idx+1],
    'max_to_end': data[scorer]['Pellet']['x'].values[max_idx:end_idx+1],
    'full': data[scorer]['Pellet']['x'].values[init_idx:end_idx+1]
}
pellet_full_trajectory_z = {
    'init_to_max': data[scorer]['Pellet']['y'].values[init_idx:max_idx+1],
    'max_to_end': data[scorer]['Pellet']['y'].values[max_idx:end_idx+1],
    'full': data[scorer]['Pellet']['y'].values[init_idx:end_idx+1]
}

# Create the video-overlayed plot
plot_reach_trajectories_with_video(hand_y, hand_z, pellet_y, pellet_z, frame_indices, 
                                   vid_path, os.path.join(save_path, 'reach_trajectories_video.png'), 
                                   hand_full_trajectory_y, hand_full_trajectory_z, 
                                   pellet_full_trajectory_y, pellet_full_trajectory_z)

# Create the 3D plot
plot_3d_hand_trajectories(succ_fail_trajectories, os.path.join(save_path, '3d_successful_reaches.png'))
