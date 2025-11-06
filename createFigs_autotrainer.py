# Script to create figures for reach-training grant# Script to create figures for reach-training grant

import osimport os

import numpy as npimport numpy as np

import pandas as pdimport pandas as pd

import matplotlib.pyplot as pltimport matplotlib.pyplot as plt

from mpl_toolkits.mplot3d import Axes3Dfrom mpl_toolkits.mplot3d import Axes3D



def plot_rhand_trajectory_3d(data_path_mm, curated_path, end_var='end', save_path=None):def plot_rhand_trajectory_3d(data_path_mm, curated_path, end_var='end', save_path=None):

    """    """

    Plot individual R_Hand trajectories in 3D based on curated data indices.    Plot individual R_Hand trajectories in 3D based on curated data indices.

        

    Parameters:    Parameters:

    - data_path_mm: Path to the HDF5 file containing filtered 3D data    - data_path_mm: Path to the HDF5 file containing filtered 3D data

    - curated_path: Path to Excel file with trajectory indices and behaviors    - curated_path: Path to Excel file with trajectory indices and behaviors

    - end_var: 'max' to stop at reachMax, 'end' to stop at reachEnd    - end_var: 'max' to stop at reachMax, 'end' to stop at reachEnd

    - save_path: Path to save the plot (optional)    - save_path: Path to save the plot (optional)

    """    """

    # Load data    # Load data

    data_mm = pd.read_hdf(data_path_mm)    data_mm = pd.read_hdf(data_path_mm)

    curated_data = pd.read_excel(curated_path)    curated_data = pd.read_excel(curated_path)

        

    # Create 3D plot    # Create 3D plot

    fig = plt.figure(figsize=(12, 8))    fig = plt.figure(figsize=(12, 8))

    ax = fig.add_subplot(111, projection='3d')    ax = fig.add_subplot(111, projection='3d')

        

    # Color mapping for behaviors    # Color mapping for behaviors

    behavior_colors = {    behavior_colors = {

        'dropped': 'red',        'dropped': 'red',

        'grabbed': 'green',         'grabbed': 'green', 

        'missed': 'purple'        'missed': 'purple'

    }    }

        

    # Plot each trajectory    # Plot each trajectory

    for idx, row in curated_data.iterrows():    for idx, row in curated_data.iterrows():

        init_frame = int(row['reachInit'])        init_frame = int(row['reachInit'])

        max_frame = int(row['reachMax'])        max_frame = int(row['reachMax'])

        end_frame = int(row['reachEnd'])        end_frame = int(row['reachEnd'])

        behavior = row['behaviors']        behavior = row['behaviors']

                

        # Determine end point based on end_var        # Determine end point based on end_var

        if end_var == 'max':        if end_var == 'max':

            final_frame = max_frame            final_frame = max_frame

        else:  # end_var == 'end'        else:  # end_var == 'end'

            final_frame = end_frame            final_frame = end_frame

                

        # Extract R_Hand coordinates        # Extract R_Hand coordinates

        x_coords = data_mm['R_Hand']['x_filt'].values[init_frame:final_frame+1]        x_coords = data_mm['R_Hand']['x_filt'].values[init_frame:final_frame+1]

        y_coords = data_mm['R_Hand']['y_filt'].values[init_frame:final_frame+1]        y_coords = data_mm['R_Hand']['y_filt'].values[init_frame:final_frame+1]

        z_coords = data_mm['R_Hand']['z_filt'].values[init_frame:final_frame+1]        z_coords = data_mm['R_Hand']['z_filt'].values[init_frame:final_frame+1]

                

        # Plot trajectory line        # Plot trajectory line

        ax.plot(x_coords, y_coords, z_coords, alpha=0.7, linewidth=2)        ax.plot(x_coords, y_coords, z_coords, alpha=0.7, linewidth=2)

                

        # Add colored circle at the end point based on behavior        # Add colored circle at the end point based on behavior

        end_color = behavior_colors.get(behavior, 'black')        end_color = behavior_colors.get(behavior, 'black')

        ax.scatter(x_coords[-1], y_coords[-1], z_coords[-1],         ax.scatter(x_coords[-1], y_coords[-1], z_coords[-1], 

                  c=end_color, s=100, alpha=0.8)                  c=end_color, s=100, alpha=0.8)

        

    # Set labels and title    # Set labels and title

    ax.set_xlabel('X (mm)')    ax.set_xlabel('X (mm)')

    ax.set_ylabel('Y (mm)')    ax.set_ylabel('Y (mm)')

    ax.set_zlabel('Z (mm)')    ax.set_zlabel('Z (mm)')

    ax.set_title(f'R_Hand 3D Trajectories (ending at {end_var})')    ax.set_title(f'R_Hand 3D Trajectories (ending at {end_var})')

        

    # Add legend for behaviors    # Add legend for behaviors

    legend_elements = [plt.Line2D([0], [0], marker='o', color='w',     legend_elements = [plt.Line2D([0], [0], marker='o', color='w', 

                                 markerfacecolor=color, markersize=10, label=behavior)                                 markerfacecolor=color, markersize=10, label=behavior)

                      for behavior, color in behavior_colors.items()]                      for behavior, color in behavior_colors.items()]

    ax.legend(handles=legend_elements)    ax.legend(handles=legend_elements)

        

    # Save if path provided    # Save if path provided

    if save_path:    if save_path:

        plt.savefig(save_path, dpi=300, bbox_inches='tight')        plt.savefig(save_path, dpi=300, bbox_inches='tight')

        

    plt.show()    plt.show()



def plot_rhand_trajectory_2d_zy(data_path_mm, curated_path, end_var='end', save_path=None):def plot_rhand_trajectory_2d_zy(data_path_mm, curated_path, end_var='end', save_path=None):

    """    """

    Plot individual R_Hand trajectories in 2D (Z vs Y) based on curated data indices.    Plot individual R_Hand trajectories in 2D (Z vs Y) based on curated data indices.

        

    Parameters:    Parameters:

    - data_path_mm: Path to the HDF5 file containing filtered 3D data    - data_path_mm: Path to the HDF5 file containing filtered 3D data

    - curated_path: Path to Excel file with trajectory indices and behaviors      - curated_path: Path to Excel file with trajectory indices and behaviors  

    - end_var: 'max' to stop at reachMax, 'end' to stop at reachEnd    - end_var: 'max' to stop at reachMax, 'end' to stop at reachEnd

    - save_path: Path to save the plot (optional)    - save_path: Path to save the plot (optional)

    """    """

    # Load data    # Load data

    data_mm = pd.read_hdf(data_path_mm)    data_mm = pd.read_hdf(data_path_mm)

    curated_data = pd.read_excel(curated_path)    curated_data = pd.read_excel(curated_path)

        

    # Create 2D plot    # Create 2D plot

    fig, ax = plt.subplots(figsize=(10, 8))    fig, ax = plt.subplots(figsize=(10, 8))

        

    # Color mapping for behaviors    # Color mapping for behaviors

    behavior_colors = {    behavior_colors = {

        'dropped': 'red',        'dropped': 'red',

        'grabbed': 'green',        'grabbed': 'green',

        'missed': 'purple'        'missed': 'purple'

    }    }

        

    # Plot each trajectory    # Plot each trajectory

    for idx, row in curated_data.iterrows():    for idx, row in curated_data.iterrows():

        init_frame = int(row['reachInit'])        init_frame = int(row['reachInit'])

        max_frame = int(row['reachMax'])        max_frame = int(row['reachMax'])

        end_frame = int(row['reachEnd'])        end_frame = int(row['reachEnd'])

        behavior = row['behaviors']        behavior = row['behaviors']

                

        # Determine end point based on end_var        # Determine end point based on end_var

        if end_var == 'max':        if end_var == 'max':

            final_frame = max_frame            final_frame = max_frame

        else:  # end_var == 'end'        else:  # end_var == 'end'

            final_frame = end_frame            final_frame = end_frame

                

        # Extract R_Hand Y and Z coordinates        # Extract R_Hand Y and Z coordinates

        y_coords = data_mm['R_Hand']['y_filt'].values[init_frame:final_frame+1]        y_coords = data_mm['R_Hand']['y_filt'].values[init_frame:final_frame+1]

        z_coords = data_mm['R_Hand']['z_filt'].values[init_frame:final_frame+1]        z_coords = data_mm['R_Hand']['z_filt'].values[init_frame:final_frame+1]

                

        # Plot trajectory line        # Plot trajectory line

        ax.plot(y_coords, z_coords, alpha=0.7, linewidth=2)        ax.plot(y_coords, z_coords, alpha=0.7, linewidth=2)

                

        # Add colored circle at the end point based on behavior        # Add colored circle at the end point based on behavior

        end_color = behavior_colors.get(behavior, 'black')        end_color = behavior_colors.get(behavior, 'black')

        ax.scatter(y_coords[-1], z_coords[-1],         ax.scatter(y_coords[-1], z_coords[-1], 

                  c=end_color, s=100, alpha=0.8)                  c=end_color, s=100, alpha=0.8)

        

    # Set labels and title    # Set labels and title

    ax.set_xlabel('Y (mm)')    ax.set_xlabel('Y (mm)')

    ax.set_ylabel('Z (mm)')    ax.set_ylabel('Z (mm)')

    ax.set_title(f'R_Hand 2D Trajectories - Z vs Y (ending at {end_var})')    ax.set_title(f'R_Hand 2D Trajectories - Z vs Y (ending at {end_var})')

        

    # Add legend for behaviors    # Add legend for behaviors

    legend_elements = [plt.Line2D([0], [0], marker='o', color='w',     legend_elements = [plt.Line2D([0], [0], marker='o', color='w', 

                                 markerfacecolor=color, markersize=10, label=behavior)                                 markerfacecolor=color, markersize=10, label=behavior)

                      for behavior, color in behavior_colors.items()]                      for behavior, color in behavior_colors.items()]

    ax.legend(handles=legend_elements)    ax.legend(handles=legend_elements)

        

    # Add grid    # Add grid

    ax.grid(True, alpha=0.3)    ax.grid(True, alpha=0.3)

        

    # Save if path provided    # Save if path provided

    if save_path:    if save_path:

        plt.savefig(save_path, dpi=300, bbox_inches='tight')        plt.savefig(save_path, dpi=300, bbox_inches='tight')

        

    plt.show()    plt.show()



def main():def main():

    """    """

    Example usage of the plotting functions.    Example usage of the plotting functions.

    """    """

    # Example file paths - update these to your actual paths    # Example file paths - update these to your actual paths

    data_path_mm = r"Z:\PHYS\ChristieLab\Data\ReachingData\CompressedData\20251023\christielab09\session002\20251023_christielab09_session002_filtered3D.h5"    data_path_mm = r"Z:\PHYS\ChristieLab\Data\ReachingData\CompressedData\20251023\christielab09\session002\20251023_christielab09_session002_filtered3D.h5"

    curated_path = r"C:\Users\reynoben\Documents\Curators\michelle-fixed-cam\20251023_christielab09_session002_michelle-fixed-cam.xlsx"    curated_path = r"C:\Users\reynoben\Documents\Curators\michelle-fixed-cam\20251023_christielab09_session002_michelle-fixed-cam.xlsx"

    save_dir = r"C:\Users\reynoben\Documents\Curators\michelle-fixed-cam"    save_dir = r"C:\Users\reynoben\Documents\Curators\michelle-fixed-cam"

        

    # Create 3D plot ending at 'max'    # Create 3D plot ending at 'max'

    plot_rhand_trajectory_3d(    plot_rhand_trajectory_3d(

        data_path_mm=data_path_mm,        data_path_mm=data_path_mm,

        curated_path=curated_path,        curated_path=curated_path,

        end_var='max',        end_var='max',

        save_path=os.path.join(save_dir, 'rhand_3d_trajectories_max.png')        save_path=os.path.join(save_dir, 'rhand_3d_trajectories_max.png')

    )    )

        

    # Create 3D plot ending at 'end'    # Create 3D plot ending at 'end'

    plot_rhand_trajectory_3d(    plot_rhand_trajectory_3d(

        data_path_mm=data_path_mm,        data_path_mm=data_path_mm,

        curated_path=curated_path,        curated_path=curated_path,

        end_var='end',        end_var='end',

        save_path=os.path.join(save_dir, 'rhand_3d_trajectories_end.png')        save_path=os.path.join(save_dir, 'rhand_3d_trajectories_end.png')

    )    )

        

    # Create 2D plot ending at 'max'    # Create 2D plot ending at 'max'

    plot_rhand_trajectory_2d_zy(    plot_rhand_trajectory_2d_zy(

        data_path_mm=data_path_mm,        data_path_mm=data_path_mm,

        curated_path=curated_path,        curated_path=curated_path,

        end_var='max',        end_var='max',

        save_path=os.path.join(save_dir, 'rhand_2d_zy_trajectories_max.png')        save_path=os.path.join(save_dir, 'rhand_2d_zy_trajectories_max.png')

    )    )

        

    # Create 2D plot ending at 'end'    # Create 2D plot ending at 'end'

    plot_rhand_trajectory_2d_zy(    plot_rhand_trajectory_2d_zy(

        data_path_mm=data_path_mm,        data_path_mm=data_path_mm,

        curated_path=curated_path,        curated_path=curated_path,

        end_var='end',        end_var='end',

        save_path=os.path.join(save_dir, 'rhand_2d_zy_trajectories_end.png')        save_path=os.path.join(save_dir, 'rhand_2d_zy_trajectories_end.png')

    )    )



if __name__ == "__main__":if __name__ == "__main__":

    main()    main()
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
        print(f"Processing reach: {row['behaviors']} at index {row['reachInit']} to {row['reachMax']}")
        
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
    print(f"Total successful trajectories: {len(succ_trajectories)}")
    print(f"Total failed trajectories: {len(fail_trajectories)}")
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
    """Plot 3D hand trajectories without axes or text labels, filtering by z-value criteria and y-value distribution."""
    succ_trajectories, fail_trajectories = data
    
    # First filter by z-value criteria
    z_filtered_succ = []
    for traj in succ_trajectories:
        z_start = traj[0, 2]  # z-value of start point
        if 10 < z_start < 15:
            z_filtered_succ.append(traj)
    
    z_filtered_fail = []
    for traj in fail_trajectories:
        z_start = traj[0, 2]  # z-value of start point
        if 10 < z_start < 15:
            z_filtered_fail.append(traj)
    
    #redefine to prevent filtering
    z_filtered_succ = succ_trajectories
    z_filtered_fail = fail_trajectories
    
    # Collect all starting y-values for bell curve analysis
    all_y_start_values = []
    for traj in z_filtered_succ + z_filtered_fail:
        all_y_start_values.append(traj[0, 1])  # y-value of start point
    

    
    # Calculate the middle 65% range for y-values
    y_values_sorted = np.sort(all_y_start_values)
    lower_percentile = 0 # (100-65)/2 = 17.5
    upper_percentile = 100  # 100 - 17.5 = 82.5
    
    lower_bound = np.percentile(y_values_sorted, lower_percentile)
    upper_bound = np.percentile(y_values_sorted, upper_percentile)
    
    # Further filter trajectories to only include those with y-values in the middle 65%
    y_filtered_succ = []
    for traj in z_filtered_succ:
        y_start = traj[0, 1]
        if lower_bound <= y_start <= upper_bound:
            y_filtered_succ.append(traj)
    
    y_filtered_fail = []
    for traj in z_filtered_fail:
        y_start = traj[0, 1]
        if lower_bound <= y_start <= upper_bound:
            y_filtered_fail.append(traj)
    
    # Create the 3D plot with filtered trajectories
    fig = plt.figure(figsize=(10, 8), facecolor='white')
    ax = fig.add_subplot(111, projection='3d')
    
    # Set white background for the entire figure
    ax.set_facecolor('white')
    
    # Plot success trajectories first (lower zorder)
    for traj in y_filtered_succ:
        # Use x values from data instead of frame numbers
        x_values = traj[:, 0]
        y_values = traj[:, 1]
        z_values = traj[:, 2]
        
        # Apply smoothing to each dimension
        x_smooth = smooth_trajectory(x_values)
        y_smooth = smooth_trajectory(y_values)
        z_smooth = smooth_trajectory(z_values)
        
        # Plot the line in the same neutral color for all trajectories (lower zorder)
        ax.plot(x_smooth, y_smooth, z_smooth, color='gray', alpha=0.7, zorder=10)
                
        # Mark the starting point with a small blue dot with white outline
        ax.scatter(x_smooth[0], y_smooth[0], z_smooth[0], color='blue', s=30, zorder=20, edgecolors='white', linewidths=1)
        
        # Mark the end point with a small green dot for successful reaches with white outline
        ax.scatter(x_smooth[-1], y_smooth[-1], z_smooth[-1], color='green', s=30, zorder=30, edgecolors='#01a049', linewidths=1)
    
    # Plot fail trajectories with higher zorder to ensure they're always on top
    for traj in y_filtered_fail:
        # Use x values from data instead of frame numbers
        x_values = traj[:, 0]
        y_values = traj[:, 1]
        z_values = traj[:, 2]
        
        # Apply smoothing to each dimension
        x_smooth = smooth_trajectory(x_values)
        y_smooth = smooth_trajectory(y_values)
        z_smooth = smooth_trajectory(z_values)
        
        # Plot the line with higher zorder to ensure it appears on top
        ax.plot(x_smooth, y_smooth, z_smooth, color='gray', alpha=0.7, zorder=40)
                
        # Mark the starting point with a small blue dot, higher zorder
        ax.scatter(x_smooth[0], y_smooth[0], z_smooth[0], color='blue', s=30, zorder=50, edgecolors='white', linewidths=1)
        
        # Mark the end point with a small red dot for failed reaches, highest zorder
        ax.scatter(x_smooth[-1], y_smooth[-1], z_smooth[-1], color='red', s=30, zorder=60, edgecolors='#980002', linewidths=1)
    
    # Remove axes and labels
    ax.set_axis_off()
    
    # Set zlim to maintain orientation and view angle for consistency
    ax.set_zlim(ax.get_zlim()[::-1])
    
    # Zoom out by increasing the axis limits by 30%
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    z_min, z_max = ax.get_zlim()
    
    x_range = x_max - x_min
    y_range = y_max - y_min
    z_range = z_max - z_min
    
    ax.set_xlim(x_min - 0.15*x_range, x_max + 0.15*x_range)
    ax.set_ylim(y_min - 0.15*y_range, y_max + 0.15*y_range)
    ax.set_zlim(z_min - 0.15*z_range, z_max + 0.15*z_range)
    
    # Add a Cartesian coordinate system at origin with fixed arrow length of 3mm
    # Use 3mm for each arrow (fixed physical measurement)
    arrow_length = 3.0  # 3mm fixed length
    
    # Calculate the origin position (at the minimum values of the axes)
    origin = np.array([x_min, y_min-4, z_min+2])
    
    # Draw the coordinate axes with improved arrows
    # X-axis (left) - red (flipped to point right instead of left)
    ax.quiver(origin[0], origin[1], origin[2], 
              -arrow_length, 0, 0, 
              color='red', arrow_length_ratio=0.15, linewidth=2.5, zorder=70)
    # Y-axis (forward) - green  
    ax.quiver(origin[0], origin[1], origin[2], 
              0, arrow_length, 0, 
              color='green', arrow_length_ratio=0.15, linewidth=2.5, zorder=70)
    # Z-axis (up) - blue (flipped to point down instead of up)
    ax.quiver(origin[0], origin[1], origin[2], 
              0, 0, -arrow_length, 
              color='blue', arrow_length_ratio=0.15, linewidth=2.5, zorder=70)
    
    # Add labels with appropriate offsets
    label_offset = arrow_length * 0.25
    
    # Label for X-axis (now pointing right instead of left)
    ax.text(origin[0] - arrow_length - label_offset, origin[1], origin[2], 
            "left", color='black', fontsize=9, ha='right', va='bottom', zorder=70)
    
    # Label for Y-axis (forward)
    ax.text(origin[0], origin[1] + arrow_length + label_offset, origin[2], 
            "forward", color='black', fontsize=9, ha='left', va='center', zorder=70)
    
    # Label for Z-axis (now pointing down instead of up)
    ax.text(origin[0], origin[1], origin[2] - arrow_length - label_offset, 
            "up", color='black', fontsize=9, ha='center', va='center', zorder=70)
    
    #label scale at origin
    ax.text(origin[0] - 0.5, origin[1] - 0.5, origin[2] + 0.5,
            "3mm", color='black', fontsize=9, ha='right', va='top', zorder=70)
    
    # Set view angle
    ax.view_init(elev=0, azim=15)
    
    # Legend is needed to identify points
    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=6, label='Start Point'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='green', markersize=6, label='Success End Point'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=6, label='Fail End Point')
    ]
    
    # Create smaller legend in top right with tight bbox
    legend = ax.legend(handles=legend_elements, 
                      loc='upper right',
                      fontsize=7,
                      markerscale=0.8,
                      framealpha=0.9,
                      handlelength=1.0,
                      handletextpad=0.5,
                      borderpad=0.3,
                      labelspacing=0.4,
                      bbox_to_anchor=(0.85, 0.525))
    
    plt.tight_layout()
    # Save with white background (not transparent)
    plt.savefig(save_path, dpi=300, facecolor='white')
    
    # Also save as SVG for vector graphics
    svg_save_path = save_path.replace('.png', '.svg')
    plt.savefig(svg_save_path, format='svg', facecolor='white')
    
    plt.close()
    
    # Return the number of trajectories in each category for reporting
    return {
        'total_trajectories': len(succ_trajectories) + len(fail_trajectories),
        'z_filtered': len(z_filtered_succ) + len(z_filtered_fail),
        'final_trajectories': len(y_filtered_succ) + len(y_filtered_fail),
        'success_trajectories': len(y_filtered_succ),
        'fail_trajectories': len(y_filtered_fail)
    }

def plot_reach_trajectories_with_video(hand, pellet, indices, video_path, save_path):
    """Plot reach trajectories overlaid on video frames with specific requirements for each subplot."""
    phases = ['init', 'max', 'end']
    colors = ['blue', 'green', 'white','#9a0200' ]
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
            # pellet_point = ax.scatter(pellet['x']['init'], pellet['y']['init'], 
            #                          color='red', s=100, edgecolors='black', zorder=3, marker='*')
            
            # Add to legend only once
            if i == 0:
                # handles.append(pellet_point)
                # labels_list.append('Pellet')
                handles.append(init_hand)
                labels_list.append(f'Hand {labels[0]}')
            
        # Plot 2: Trajectory from init to max, positions at max
        elif i == 1:
            # Apply smoothing to trajectory
            x_smooth = smooth_trajectory(hand['full_x']['init_to_max'])
            y_smooth = smooth_trajectory(hand['full_y']['init_to_max'])
            
            traj_line = ax.plot(x_smooth, y_smooth, 
                               color=colors[3], linewidth=2, zorder=2)
            
            if 'Trajectory' not in labels_list:
                handles.append(traj_line[0])
                labels_list.append('Trajectory')
            
            # ax.scatter(pellet['x']['max'], pellet['y']['max'], 
            #           color='red', s=100, edgecolors='black', zorder=3, marker='*')
            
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
                   color=colors[3], linewidth=2, zorder=2)
            
            # ax.scatter(pellet['x']['end'], pellet['y']['end'], 
            #           color='red', s=100, edgecolors='black', zorder=3, marker='*')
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
    save_path = r"C:\Users\reynoben\Documents\Curators\michelle-fixed-cam"
    
    vid_path = r"Z:\PHYS\ChristieLab\Data\ReachingData\CompressedData\20251023\christielab09\session002\20251023_christielab09_session002_left.mp4"
    data_path_mm = r"Z:\PHYS\ChristieLab\Data\ReachingData\CompressedData\20251023\christielab09\session002\20251023_christielab09_session002_filtered3D.h5"
    curated_path = r"C:\Users\reynoben\Documents\Curators\michelle-fixed-cam\20251023_christielab09_session002_michelle-fixed-cam.xlsx"
    id = '20251023_christielab09_session002'

    # Extract indices from curated data
    reach_ndx = 2  # Example reach index, can be adjusted
    indices = extract_indices(curated_path, reachndx=reach_ndx)
    
    # Process 3D plot data (mm data)
    data_mm = pd.read_hdf(data_path_mm)
    is_dlc_mm = 'DLC' in data_path_mm
    scorer_mm = data_mm.columns.levels[0][0] if is_dlc_mm else None
    succ_trajectories, fail_trajectories = get_3d_trajectories(data_mm, curated_path, is_dlc_mm, scorer_mm)
    

    scorer_pixels = data_pixels.columns.levels[0][0] if is_dlc_pixels else None
    hand, pellet = get_trajectory_points(data_pixels, indices, is_dlc_pixels, scorer_pixels)
    
    # Create plots
    plot_3d_hand_trajectories([succ_trajectories, fail_trajectories], 
                              os.path.join(save_path, f'{id}_3d_reaches.png'))
    
    plot_reach_trajectories_with_video(hand, pellet, indices, vid_path,
                                      os.path.join(save_path, f'{id}_overlayed_reach_trajectory_row{reach_ndx-2}.png'))

if __name__ == "__main__":
    main()
