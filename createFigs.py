# Optimized script to create figures for reach-training grant
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from mpl_toolkits.mplot3d import proj3d
import cv2
from scipy.signal import savgol_filter, medfilt
from scipy.interpolate import interp1d, UnivariateSpline
from scipy.ndimage import uniform_filter1d, gaussian_filter1d
from matplotlib.lines import Line2D

def apply_gamma_correction(image, gamma):
    """Apply gamma correction to brighten/darken image."""
    if gamma == 1.0:
        return image
    
    # Build lookup table for gamma correction
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    
    # Apply gamma correction
    return cv2.LUT(image, table)

def apply_sharpening(image):
    """Apply sharpening filter to improve image clarity using kernel convolution."""
    # Define sharpening kernel
    kernel = np.array([[-1, -1, -1],
                       [-1,  9, -1], 
                       [-1, -1, -1]])
    
    # Apply sharpening filter
    sharpened = cv2.filter2D(image, -1, kernel)
    return sharpened

def apply_gaussian_sharpening(image):
    """Apply sharpening using Gaussian blur and unsharp mask technique."""
    # Create Gaussian blurred version
    blurred = cv2.GaussianBlur(image, (0, 0), 3)
    
    # Apply unsharp mask: original * 1.5 - blurred * 0.5
    sharpened = cv2.addWeighted(image, 1.5, blurred, -0.5, 0)
    
    return sharpened

def process_frame(frame, gamma=1.0, sharpen=False, sharpen_method="kernel"):
    """Apply image processing to a video frame."""
    processed_frame = frame.copy()
    
    # Apply gamma correction
    if gamma != 1.0:
        processed_frame = apply_gamma_correction(processed_frame, gamma)
    
    # Apply sharpening
    if sharpen:
        if sharpen_method == "gaussian":
            processed_frame = apply_gaussian_sharpening(processed_frame)
        else:  # default to "kernel"
            processed_frame = apply_sharpening(processed_frame)
    
    return processed_frame

def extract_indices(curated_path, reachndx=34):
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


def detect_outliers_and_interpolate(trajectory, outlier_threshold=3.0, method='linear'):
    """Detect outliers based on sudden jumps and interpolate them.
    
    Args:
        trajectory: Array of trajectory points
        outlier_threshold: Threshold for detecting outliers (in standard deviations of velocity)
        method: Interpolation method ('linear', 'cubic', 'spline')
        
    Returns:
        Cleaned trajectory with outliers interpolated
    """
    if len(trajectory) < 3:
        return trajectory
    
    trajectory = np.array(trajectory)
    
    # Calculate velocity (differences between consecutive points)
    velocity = np.diff(trajectory)
    
    # Calculate velocity statistics
    velocity_mean = np.nanmean(velocity)
    velocity_std = np.nanstd(velocity)
    
    # Detect outliers based on velocity
    outlier_mask = np.abs(velocity - velocity_mean) > (outlier_threshold * velocity_std)
    
    # Convert to indices (outlier points are at i+1 for velocity at i)
    outlier_indices = np.where(outlier_mask)[0] + 1
    
    if len(outlier_indices) == 0:
        return trajectory
    
    # Create a copy of trajectory for cleaning
    cleaned_trajectory = trajectory.copy()
    
    # Get valid (non-outlier) points for interpolation
    valid_mask = np.ones(len(trajectory), dtype=bool)
    valid_mask[outlier_indices] = False
    
    if np.sum(valid_mask) < 2:  # Need at least 2 valid points for interpolation
        return trajectory
    
    # Interpolate outlier points
    valid_indices = np.where(valid_mask)[0]
    valid_values = trajectory[valid_mask]
    
    if method == 'linear':
        interpolator = interp1d(valid_indices, valid_values, kind='linear', 
                               bounds_error=False, fill_value='extrapolate')
    elif method == 'cubic' and len(valid_indices) >= 4:
        interpolator = interp1d(valid_indices, valid_values, kind='cubic', 
                               bounds_error=False, fill_value='extrapolate')
    elif method == 'spline' and len(valid_indices) >= 4:
        interpolator = UnivariateSpline(valid_indices, valid_values, s=0)
    else:
        # Fallback to linear if not enough points for higher order methods
        interpolator = interp1d(valid_indices, valid_values, kind='linear', 
                               bounds_error=False, fill_value='extrapolate')
    
    # Replace outlier points with interpolated values
    cleaned_trajectory[outlier_indices] = interpolator(outlier_indices)
    
    print(f"Interpolated {len(outlier_indices)} outlier points using {method} interpolation")
    
    return cleaned_trajectory


def smooth_trajectory_advanced(trajectory, method='savgol', **kwargs):
    """Apply various smoothing methods to trajectory data.
    
    Args:
        trajectory: Array of trajectory points to smooth
        method: Smoothing method ('savgol', 'gaussian', 'median', 'moving_average', 'spline')
        **kwargs: Method-specific parameters
        
    Returns:
        Smoothed trajectory data
    """
    trajectory = np.array(trajectory)
    
    if len(trajectory) < 3:
        return trajectory
    
    # Remove NaN values for processing
    valid_mask = ~np.isnan(trajectory)
    if not np.any(valid_mask):
        return trajectory
    
    valid_trajectory = trajectory[valid_mask]
    valid_indices = np.where(valid_mask)[0]
    
    if len(valid_trajectory) < 3:
        return trajectory
    
    if method == 'savgol':
        window_length = kwargs.get('window_length', 11)
        polyorder = kwargs.get('polyorder', 3)
        
        # Ensure window length is odd and valid
        if window_length % 2 == 0:
            window_length += 1
        window_length = min(window_length, len(valid_trajectory))
        if window_length < 3:
            window_length = 3
        polyorder = min(polyorder, window_length - 1)
        
        smoothed = savgol_filter(valid_trajectory, window_length, polyorder)
        
    elif method == 'gaussian':
        sigma = kwargs.get('sigma', 2.0)
        smoothed = gaussian_filter1d(valid_trajectory, sigma)
        
    elif method == 'median':
        kernel_size = kwargs.get('kernel_size', 5)
        kernel_size = min(kernel_size, len(valid_trajectory))
        if kernel_size % 2 == 0:
            kernel_size += 1
        smoothed = medfilt(valid_trajectory, kernel_size)
        
    elif method == 'moving_average':
        window_size = kwargs.get('window_size', 5)
        smoothed = uniform_filter1d(valid_trajectory, size=window_size)
        
    elif method == 'spline':
        smoothing_factor = kwargs.get('smoothing_factor', None)
        if len(valid_trajectory) >= 4:
            # Create spline interpolator
            spline = UnivariateSpline(valid_indices, valid_trajectory, s=smoothing_factor)
            smoothed = spline(valid_indices)
        else:
            # Fallback to linear interpolation for few points
            smoothed = valid_trajectory
            
    else:
        print(f"Unknown smoothing method: {method}. Using original trajectory.")
        return trajectory
    
    # Reconstruct full trajectory with smoothed values
    result = trajectory.copy()
    result[valid_mask] = smoothed
    
    return result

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

def plot_single_reach_overlay(vid_path, curated_path, row_ndx, pixel_data_path, save_path):
    """
    Overlay trajectories at different points of a single reach trajectory.
    
    Args:
        vid_path: Path to video file
        curated_path: Path to curator Excel file
        row_ndx: Row index to use from curator file
        pixel_data_path: Path to H5 file with pixel data
        save_path: Path to save the output figure
    """
    # Load curator data and extract indices
    curated_data = pd.read_excel(curated_path)
    row = curated_data.iloc[row_ndx]
    indices = {
        'init': int(row['reachInit']),
        'max': int(row['reachMax']),
        'end': int(row['reachEnd'])
    }
    
    # Load pixel data
    data = pd.read_hdf(pixel_data_path)
    is_dlc = 'DLC' in pixel_data_path
    scorer = data.columns.levels[0][0] if is_dlc else None
    
    # Extract right hand trajectory using likelihood-based selection
    if is_dlc:
        # Collapse right hand categories (assuming RH_ prefix instead of SdH_/FtH_)
        rh_categories = ['RH_Flat', 'RH_Spread', 'RH_Grab']
        
        # Check if RH categories exist, otherwise use the existing categories
        available_cats = [cat for cat in rh_categories if cat in data[scorer].columns.levels[1]]
        if not available_cats:
            # Fall back to the existing categories if RH_ not found
            available_cats = ['SdH_Flat', 'SdH_Spread', 'SdH_Grab', 'FtH_Reach', 'FtH_Grasp']
            available_cats = [cat for cat in available_cats if cat in data[scorer].columns.levels[1]]
        
        likelihood_array = np.array([data[scorer][cat]['likelihood'].values for cat in available_cats]).T
        x_array = np.array([data[scorer][cat]['x'].values for cat in available_cats]).T
        y_array = np.array([data[scorer][cat]['y'].values for cat in available_cats]).T
        
        col_index = np.argmax(likelihood_array, axis=1)
        row_index = np.arange(len(data))
        x2keep = x_array[row_index, col_index]
        y2keep = y_array[row_index, col_index]
    else:
        # For non-DLC data, use direct coordinates
        x2keep = data['Hand']['x'].values
        y2keep = data['Hand']['y'].values
    
    # Create figure layout
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Open video
    cap = cv2.VideoCapture(vid_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {vid_path}")
        return
    
    phases = ['init', 'max', 'end']
    colors = ['blue', 'green', 'red']
    labels = ['Init', 'Max', 'End']
    
    for i, (phase, ax) in enumerate(zip(phases, axes)):
        frame_idx = indices[phase]
        
        # Get and display video frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            print(f"Warning: Could not read frame {frame_idx} for phase {phase}")
            ax.set_title(f"Frame {frame_idx} not found")
            ax.axis('off')
            continue
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ax.imshow(frame_rgb)
        
        if i == 0:
            # First image: Single circle at hand position at reachInit
            ax.scatter(x2keep[indices['init']], y2keep[indices['init']], 
                      color=colors[0], s=100, edgecolors='black', zorder=4)
            ax.set_title(f'Reach Init (Frame {frame_idx})')
            
        elif i == 1:
            # Second image: Trajectory from init to max with circles at both points
            init_to_max_x = x2keep[indices['init']:indices['max']+1]
            init_to_max_y = y2keep[indices['init']:indices['max']+1]
            
            # Apply smoothing to trajectory
            x_smooth = smooth_trajectory(init_to_max_x)
            y_smooth = smooth_trajectory(init_to_max_y)
            
            # Plot trajectory
            ax.plot(x_smooth, y_smooth, color='orange', linewidth=2, zorder=2)
            
            # Plot circles at init and max
            ax.scatter(x2keep[indices['init']], y2keep[indices['init']], 
                      color=colors[0], s=100, edgecolors='black', zorder=4)
            ax.scatter(x2keep[indices['max']], y2keep[indices['max']], 
                      color=colors[1], s=100, edgecolors='black', zorder=4)
            ax.set_title(f'Reach Max (Frame {frame_idx})')
            
        elif i == 2:
            # Third image: Full trajectory with all three circles
            # Trajectory from init to max
            init_to_max_x = x2keep[indices['init']:indices['max']+1]
            init_to_max_y = y2keep[indices['init']:indices['max']+1]
            x_smooth1 = smooth_trajectory(init_to_max_x)
            y_smooth1 = smooth_trajectory(init_to_max_y)
            ax.plot(x_smooth1, y_smooth1, color='orange', linewidth=2, zorder=2)
            
            # Trajectory from max to end
            max_to_end_x = x2keep[indices['max']:indices['end']+1]
            max_to_end_y = y2keep[indices['max']:indices['end']+1]
            x_smooth2 = smooth_trajectory(max_to_end_x)
            y_smooth2 = smooth_trajectory(max_to_end_y)
            ax.plot(x_smooth2, y_smooth2, color='purple', linewidth=2, zorder=2)
            
            # Plot circles at all three points
            ax.scatter(x2keep[indices['init']], y2keep[indices['init']], 
                      color=colors[0], s=100, edgecolors='black', zorder=4)
            ax.scatter(x2keep[indices['max']], y2keep[indices['max']], 
                      color=colors[1], s=100, edgecolors='black', zorder=4)
            ax.scatter(x2keep[indices['end']], y2keep[indices['end']], 
                      color=colors[2], s=100, edgecolors='black', zorder=4)
            ax.set_title(f'Reach End (Frame {frame_idx})')
        
        ax.axis('off')
    
    # Add legend
    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', 
                  markersize=8, label='Init Point'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='green', 
                  markersize=8, label='Max Point'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='red', 
                  markersize=8, label='End Point'),
        plt.Line2D([0], [0], color='orange', linewidth=2, label='Init to Max'),
        plt.Line2D([0], [0], color='purple', linewidth=2, label='Max to End')
    ]
    
    fig.legend(handles=legend_elements, loc='lower center', ncol=5, 
              bbox_to_anchor=(0.5, -0.05), fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    cap.release()
    
    print(f"Single reach overlay saved to: {save_path}")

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

def reach_end_overlay(vid_path, data_path_mm, pixel_data_path, curated_path, frame_number, save_path, export_type='png', gamma=1.0, sharpen=False, sharpen_method="kernel", smooth_trajectory_enabled=True, smooth_method='savgol', smooth_window=11, smooth_polyorder=3, smooth_sigma=2.0, smooth_kernel_size=5, smooth_window_size=5, smooth_spline_factor=None, interpolate_outliers=True, outlier_threshold=3.0, interpolation_method='linear', override_end_frame=None, plot_pellet_trajectory=False, pellet_trajectory_color='cyan'):
    """
    Create an overlay figure showing a specific frame with hand trajectory from reach init to that frame,
    plus pellet location overlay. Adapted for createFigs.py data structure.
    
    Args:
        vid_path: Path to video file
        data_path_mm: Path to H5 file with 3D mm data (for pellet coordinates)
        pixel_data_path: Path to H5 file with pixel data (DLC format)
        curated_path: Path to curator Excel file
        frame_number: Specific frame number to display (0-based indexing)
        save_path: Path to save the output figure
        export_type: File format for exported figure ('png', 'eps', 'svg', etc.)
        gamma: Gamma correction factor (default=1.0, >1.0 brightens, <1.0 darkens)
        sharpen: Whether to apply sharpening filter to improve image clarity (default=False)
        sharpen_method: Sharpening method - "kernel" (convolution) or "gaussian" (unsharp mask)
        smooth_trajectory_enabled: Whether to apply trajectory smoothing (default=True)
        smooth_method: Smoothing method - 'savgol', 'gaussian', 'median', 'moving_average', 'spline' (default='savgol')
        smooth_window: Window length for Savitzky-Golay smoothing filter (default=11)
        smooth_polyorder: Polynomial order for Savitzky-Golay filter (default=3)
        smooth_sigma: Standard deviation for Gaussian smoothing (default=2.0)
        smooth_kernel_size: Kernel size for median filter (default=5)
        smooth_window_size: Window size for moving average (default=5)
        smooth_spline_factor: Smoothing factor for spline (None=auto, 0=interpolating spline)
        interpolate_outliers: Whether to detect and interpolate outlier points (default=True)
        outlier_threshold: Threshold for outlier detection in standard deviations (default=3.0)
        interpolation_method: Method for outlier interpolation - 'linear', 'cubic', 'spline' (default='linear')
        override_end_frame: Optional frame number to use as end frame instead of finding from curated data (default=None)
        plot_pellet_trajectory: Whether to plot pellet trajectory alongside hand trajectory (default=False)
        pellet_trajectory_color: Color for the pellet trajectory line (default='cyan')
    
    Returns:
        None (saves figure to save_path)
    """
    # Load curator data
    curated_data = pd.read_excel(curated_path)
    
    # Handle override_end_frame if provided
    if override_end_frame is not None:
        reach_end = int(override_end_frame)
        reach_init = frame_number  # Use target frame as init when overriding
        print(f"Using override end frame: {reach_end}")
    else:
        # Find the closest reach with reachEnd > frame_number (target start)
        best_row = None
        min_distance = float('inf')
        
        for idx, row in curated_data.iterrows():
            reach_init = int(row['reachInit'])
            reach_end = int(row['reachEnd'])
            
            # Only consider reaches where reachEnd is larger than target frame
            if reach_end > frame_number:
                # Calculate distance from target frame to this reach end
                distance = reach_end - frame_number
                if distance < min_distance:
                    min_distance = distance
                    best_row = row
        
        if best_row is None:
            print(f"Error: No reach found with reachEnd > {frame_number}")
            return
        
        reach_init = int(best_row['reachInit'])
        reach_end = int(best_row['reachEnd'])
    
    # Always use the reachEnd frame as the display frame
    display_frame = reach_end
    print(f"Target start frame: {frame_number}")
    print(f"Using reach end frame {reach_end} for display")
    print(f"Will show trajectory from target start {frame_number} to reach end {reach_end}")
    
    # Load pixel data (DLC format)
    print("Loading hand trajectory data...")
    pixel_data = pd.read_hdf(pixel_data_path)
    is_dlc = 'DLC' in pixel_data_path or isinstance(pixel_data.columns, pd.MultiIndex)
    
    if is_dlc and isinstance(pixel_data.columns, pd.MultiIndex):
        scorer = pixel_data.columns.levels[0][0]
        print(f"DLC data detected, using scorer: {scorer}")
        
        # Look for right hand categories
        available_bodyparts = pixel_data.columns.get_level_values(1).unique()
        rh_categories = [bp for bp in available_bodyparts if ('RH_' in bp or 'SdH_' in bp or 'FtH_' in bp) and 'hand' not in bp.lower()]
        
        if not rh_categories:
            # Fallback to any hand-related bodyparts
            rh_categories = [bp for bp in available_bodyparts if 'hand' in bp.lower()]
            
        if not rh_categories:
            print("Warning: No hand bodyparts found, using first available bodypart")
            rh_categories = [available_bodyparts[0]]
        
        print(f"Found hand bodyparts: {rh_categories}")
        
        # Extract coordinates using likelihood-based selection
        likelihood_array = np.array([pixel_data[scorer][cat]['likelihood'].values for cat in rh_categories]).T
        x_array = np.array([pixel_data[scorer][cat]['x'].values for cat in rh_categories]).T
        y_array = np.array([pixel_data[scorer][cat]['y'].values for cat in rh_categories]).T
        
        col_index = np.argmax(likelihood_array, axis=1)
        row_index = np.arange(len(pixel_data))
        x2keep = x_array[row_index, col_index]
        y2keep = y_array[row_index, col_index]
        
        # Get pellet coordinates if available (use display_frame for position)
        if 'Pellet' in available_bodyparts:
            pellet_x_pixel = pixel_data[scorer]['Pellet']['x'].values[display_frame]
            pellet_y_pixel = pixel_data[scorer]['Pellet']['y'].values[display_frame]
            print(f"Pellet location from pixel data at display frame {display_frame}: ({pellet_x_pixel:.1f}, {pellet_y_pixel:.1f}) pixels")
            
            # Extract full pellet trajectory for the same range as hand trajectory (if plotting pellet trajectory)
            if plot_pellet_trajectory:
                pellet_x_full = pixel_data[scorer]['Pellet']['x'].values
                pellet_y_full = pixel_data[scorer]['Pellet']['y'].values
                print("Extracted pellet trajectory data for plotting")
            else:
                pellet_x_full = None
                pellet_y_full = None
        else:
            # Try to get from 3D data and estimate pixel location
            try:
                mm_data = pd.read_hdf(data_path_mm)
                # This is a placeholder - you'd need proper calibration
                pellet_x_pixel = 200  # Placeholder
                pellet_y_pixel = 200  # Placeholder
                pellet_x_full = None  # No trajectory data available
                pellet_y_full = None
                print("Warning: Pellet coordinates from 3D data require calibration")
            except:
                pellet_x_pixel = 100  # Fallback placeholder
                pellet_y_pixel = 100  # Fallback placeholder
                pellet_x_full = None  # No trajectory data available
                pellet_y_full = None
                print("Warning: Using placeholder pellet coordinates")
    else:
        print("Error: Expected DLC format with MultiIndex columns")
        return
    
    # Create the overlay figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    # Open video and get the target frame
    cap = cv2.VideoCapture(vid_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {vid_path}")
        return
    
    # Get target frame (use end frame if target frame is before end frame)
    cap.set(cv2.CAP_PROP_POS_FRAMES, display_frame)
    ret, frame = cap.read()
    
    if not ret:
        print(f"Error: Could not read frame {display_frame}")
        cap.release()
        return
    
    # Apply image processing
    frame = process_frame(frame, gamma=gamma, sharpen=sharpen, sharpen_method=sharpen_method)
    
    # Convert frame to RGB and display
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    ax.imshow(frame_rgb)
    
    # Always draw trajectory from target start to reach end
    traj_start = max(frame_number, 0)  # target start frame
    traj_end = min(reach_end, len(x2keep) - 1)  # reach end frame
    traj_label = f'Hand Trajectory (Target Start {frame_number} to Reach End {reach_end})'
    print(f"Drawing trajectory from target start frame {frame_number} to reach end frame {reach_end}")
    
    if traj_end > traj_start:
        traj_x = x2keep[traj_start:traj_end+1]
        traj_y = y2keep[traj_start:traj_end+1]
        
        # Remove NaN values
        valid_mask = ~(np.isnan(traj_x) | np.isnan(traj_y))
        traj_x_clean = traj_x[valid_mask]
        traj_y_clean = traj_y[valid_mask]
        
        if len(traj_x_clean) > 3:
            # Apply outlier interpolation if requested
            if interpolate_outliers:
                try:
                    traj_x_clean = detect_outliers_and_interpolate(traj_x_clean, 
                                                                  outlier_threshold=outlier_threshold, 
                                                                  method=interpolation_method)
                    traj_y_clean = detect_outliers_and_interpolate(traj_y_clean, 
                                                                  outlier_threshold=outlier_threshold, 
                                                                  method=interpolation_method)
                except Exception as e:
                    print(f"Warning: Outlier interpolation failed ({e}), using original coordinates")
            
            # Apply smoothing based on user parameters
            if smooth_trajectory_enabled:
                try:
                    # Prepare method-specific parameters
                    if smooth_method == 'savgol':
                        smooth_params = {'window_length': smooth_window, 'polyorder': smooth_polyorder}
                    elif smooth_method == 'gaussian':
                        smooth_params = {'sigma': smooth_sigma}
                    elif smooth_method == 'median':
                        smooth_params = {'kernel_size': smooth_kernel_size}
                    elif smooth_method == 'moving_average':
                        smooth_params = {'window_size': smooth_window_size}
                    elif smooth_method == 'spline':
                        smooth_params = {'smoothing_factor': smooth_spline_factor}
                    else:
                        smooth_params = {}
                    
                    # Apply advanced smoothing
                    traj_x_smooth = smooth_trajectory_advanced(traj_x_clean, method=smooth_method, **smooth_params)
                    traj_y_smooth = smooth_trajectory_advanced(traj_y_clean, method=smooth_method, **smooth_params)
                    
                    print(f"Applied {smooth_method} smoothing to trajectory")
                    
                except Exception as e:
                    # If smoothing fails, use original coordinates
                    print(f"Warning: {smooth_method} smoothing failed ({e}), using original coordinates")
                    traj_x_smooth = traj_x_clean
                    traj_y_smooth = traj_y_clean
            else:
                # No smoothing requested
                traj_x_smooth = traj_x_clean
                traj_y_smooth = traj_y_clean
            
            # Plot trajectory
            ax.plot(traj_x_smooth, traj_y_smooth, color='orange', linewidth=3, alpha=0.8, label=traj_label)
        else:
            ax.plot(traj_x_clean, traj_y_clean, color='orange', linewidth=3, alpha=0.8, label=traj_label)
    
    # Plot pellet trajectory if requested
    if plot_pellet_trajectory and pellet_x_full is not None and pellet_y_full is not None:
        # Extract pellet trajectory for same time range as hand trajectory
        pellet_traj_start = max(frame_number, 0)
        pellet_traj_end = min(reach_end, len(pellet_x_full) - 1)
        
        if pellet_traj_end > pellet_traj_start:
            pellet_traj_x = pellet_x_full[pellet_traj_start:pellet_traj_end+1]
            pellet_traj_y = pellet_y_full[pellet_traj_start:pellet_traj_end+1]
            
            # Remove NaN values from pellet trajectory
            pellet_valid_mask = ~(np.isnan(pellet_traj_x) | np.isnan(pellet_traj_y))
            pellet_traj_x_clean = pellet_traj_x[pellet_valid_mask]
            pellet_traj_y_clean = pellet_traj_y[pellet_valid_mask]
            
            if len(pellet_traj_x_clean) > 3:
                # Apply same smoothing to pellet trajectory if enabled
                if smooth_trajectory_enabled:
                    try:
                        # Use same smoothing parameters as hand trajectory
                        if smooth_method == 'savgol':
                            smooth_params = {'window_length': smooth_window, 'polyorder': smooth_polyorder}
                        elif smooth_method == 'gaussian':
                            smooth_params = {'sigma': smooth_sigma}
                        elif smooth_method == 'median':
                            smooth_params = {'kernel_size': smooth_kernel_size}
                        elif smooth_method == 'moving_average':
                            smooth_params = {'window_size': smooth_window_size}
                        elif smooth_method == 'spline':
                            smooth_params = {'smoothing_factor': smooth_spline_factor}
                        else:
                            smooth_params = {}
                        
                        pellet_traj_x_smooth = smooth_trajectory_advanced(pellet_traj_x_clean, method=smooth_method, **smooth_params)
                        pellet_traj_y_smooth = smooth_trajectory_advanced(pellet_traj_y_clean, method=smooth_method, **smooth_params)
                        
                        print(f"Applied {smooth_method} smoothing to pellet trajectory")
                        
                    except Exception as e:
                        print(f"Warning: Pellet trajectory smoothing failed ({e}), using original coordinates")
                        pellet_traj_x_smooth = pellet_traj_x_clean
                        pellet_traj_y_smooth = pellet_traj_y_clean
                else:
                    pellet_traj_x_smooth = pellet_traj_x_clean
                    pellet_traj_y_smooth = pellet_traj_y_clean
                
                # Plot pellet trajectory
                pellet_label = f'Pellet Trajectory (Frame {frame_number} to {reach_end})'
                ax.plot(pellet_traj_x_smooth, pellet_traj_y_smooth, 
                       color=pellet_trajectory_color, linewidth=2, alpha=0.7, 
                       linestyle='--', label=pellet_label)
            elif len(pellet_traj_x_clean) > 0:
                # Plot raw trajectory if too few points for smoothing
                pellet_label = f'Pellet Trajectory (Frame {frame_number} to {reach_end})'
                ax.plot(pellet_traj_x_clean, pellet_traj_y_clean, 
                       color=pellet_trajectory_color, linewidth=2, alpha=0.7, 
                       linestyle='--', label=pellet_label)
    
    # Plot hand position at reach end frame (where the image is from)
    if reach_end < len(x2keep) and not (np.isnan(x2keep[reach_end]) or np.isnan(y2keep[reach_end])):
        ax.scatter(x2keep[reach_end], y2keep[reach_end], 
                  color='red', s=150, edgecolors='black', linewidth=2, 
                  zorder=5, label=f'Hand End Position (Frame {reach_end})')
    
    # Plot target start frame position 
    if frame_number < len(x2keep) and not (np.isnan(x2keep[frame_number]) or np.isnan(y2keep[frame_number])):
        ax.scatter(x2keep[frame_number], y2keep[frame_number], 
                  color='blue', s=150, edgecolors='black', linewidth=2, 
                  zorder=5, label=f'Target Start Position (Frame {frame_number})')
    
    # Plot pellet location at reach end frame
    if not (np.isnan(pellet_x_pixel) or np.isnan(pellet_y_pixel)):
        ax.scatter(pellet_x_pixel, pellet_y_pixel, 
                  color='yellow', s=200, edgecolors='black', linewidth=2,
                  marker='*', zorder=6, label=f'Pellet at End (Frame {reach_end})')
    
    # Add title and labels
    if display_frame != frame_number:
        ax.set_title(f'Reach Trajectory Overlay - Target Frame {frame_number} (Displayed on End Frame {display_frame})\n'
                    f'Trajectory from Frame {frame_number} to {reach_end}', fontsize=14)
    else:
        ax.set_title(f'Reach Trajectory Overlay - Frame {frame_number}\n'
                    f'Trajectory from Frame {frame_number} to {reach_end}', fontsize=14)
    ax.legend(loc='upper right', fontsize=10)
    ax.axis('off')
    
    # Ensure save path has correct extension for export type
    base_path, _ = os.path.splitext(save_path)
    final_save_path = f"{base_path}.{export_type}"
    
    # Save figure
    plt.tight_layout()
    plt.savefig(final_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Cleanup
    cap.release()
    
    print(f"Reach end overlay saved to: {final_save_path}")

def plot_reach_velocity(data_path_mm, curated_path, save_path, frame_rate=150.0, smooth_velocity=True, smooth_window=5, 
                        color_scheme='heatmap', colormap='viridis', single_color='blue', init_max_color='blue', max_end_color='yellow',
                        show_averages=False, mark_reach_max=True, max_marker='*', max_marker_size=50, max_marker_color='black',
                        allow_negative=True):
    """
    Plot velocity profiles for reach trajectories using 3D distance data.
    
    Args:
        data_path_mm: Path to H5 file with 3D mm data
        curated_path: Path to curator Excel file
        save_path: Path to save the velocity plot
        frame_rate: Video frame rate in fps (default=150.0)
        smooth_velocity: Whether to smooth velocity data (default=True)
        smooth_window: Window size for velocity smoothing (default=5)
        color_scheme: Coloring scheme - 'heatmap', 'events', 'single' (default='heatmap')
                     'heatmap': Gradient coloring based on velocity magnitude
                     'events': Different colors for init-to-max vs max-to-end phases
                     'single': Same color for entire trajectory
        colormap: Colormap name for heatmap scheme (default='viridis')
        single_color: Color for single scheme (default='blue')
        init_max_color: Color for init-to-max phase in events scheme (default='blue')
        max_end_color: Color for max-to-end phase in events scheme (default='yellow')
        show_averages: Whether to show average success/fail lines (default=False)
        mark_reach_max: Whether to mark reach max point on trajectories (default=True)
        max_marker: Marker style for reach max points (default='*' for star)
        max_marker_size: Size of reach max markers (default=50)
        max_marker_color: Color of reach max markers (default='black')
        allow_negative: Whether to allow negative velocities (default=True)
                       True: Show signed velocities (negative when moving away from target)
                       False: Show absolute velocities (always positive)
    """
    # Load 3D mm data
    print("Loading 3D trajectory data...")
    mm_data = pd.read_hdf(data_path_mm)
    try:
        scorer = mm_data.columns.levels[0][0]
        print(f"DLC data detected, using scorer: {scorer}")
        # Extract only distance - no need for x, y, z coordinates
        hand_distance = mm_data[scorer]['Hand']['distance'].values
    except:
        print("Non-DLC format detected, using standard column names")
        # Non-DLC format - only need distance
        hand_distance = mm_data['Hand']['distance'].values
    
    # Load curated data
    curated_data = pd.read_excel(curated_path)
    
    # Define time delta for velocity calculation
    dt = 1.0 / frame_rate  # Time between frames in seconds
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Process each reach
    all_velocities = []  # For color normalization
    reach_data = []      # Store reach info for plotting
    
    print("Processing reach trajectories...")
    for idx, row in curated_data.iterrows():
        if row['behaviors'] not in ['grabbed', 'dropped']:
            continue
            
        reach_init = int(row['reachInit'])
        reach_max = int(row['reachMax'])
        reach_end = int(row['reachEnd'])
        behavior = row['behaviors']
        
        # Calculate reach lengths
        total_length = reach_end - reach_init + 1
        init_to_max_length = reach_max - reach_init + 1
        max_to_end_length = reach_end - reach_max + 1
        
        print(f"Reach {idx} ({behavior}): Total={total_length} frames, Init-to-Max={init_to_max_length} frames, Max-to-End={max_to_end_length} frames")
        
        if color_scheme == 'events':
            # For events coloring, process full trajectory but mark transition point
            # Include 10 frames before reach_init
            pre_reach_frames = 10
            start_frame = max(0, reach_init - pre_reach_frames)
            traj_dist = hand_distance[start_frame:reach_end+1]  # Extended trajectory
            
            valid_mask = ~np.isnan(traj_dist)
            if np.sum(valid_mask) < 3:
                continue  # Skip if too few valid points
                
            traj_dist_clean = traj_dist[valid_mask]
            
            # Calculate distance differences using pre-computed distance
            if allow_negative:
                distances = np.diff(traj_dist_clean)  # Use signed distance differences for velocity
                full_path_length = np.sum(np.abs(distances))  # Total path length in mm (use absolute for path length)
            else:
                distances = np.abs(np.diff(traj_dist_clean))  # Use absolute distance differences
                full_path_length = np.sum(distances)  # Total path length in mm
            
            # Convert to velocity (mm/s)
            velocities = distances / dt
            
            # Smooth velocities if requested - use moving average for significant smoothing
            if smooth_velocity and len(velocities) > smooth_window:
                try:
                    velocities_smooth = smooth_trajectory_advanced(velocities, method='moving_average', 
                                                                 window_size=smooth_window)
                except:
                    velocities_smooth = velocities
            else:
                velocities_smooth = velocities
                
            # Create time axis starting from negative time (10 frames before reach_init = time 0)
            frames_before_init = reach_init - start_frame
            start_time = -frames_before_init * dt  # Negative time for pre-reach period
            time_points = start_time + np.arange(len(velocities_smooth)) * dt
            
            # Calculate transition point (reach max) in the trajectory
            max_frame_in_traj = reach_max - start_frame  # Frame index relative to extended trajectory start
            
            # Find the closest point in the cleaned/valid trajectory to the max frame
            valid_indices = np.where(valid_mask)[0]
            if max_frame_in_traj < len(valid_indices):
                # Find the index in the cleaned trajectory that corresponds to reach_max
                max_index_in_clean = np.where(valid_indices <= max_frame_in_traj)[0]
                if len(max_index_in_clean) > 0:
                    transition_index = max_index_in_clean[-1]  # Last valid index before or at max
                else:
                    transition_index = 0
            else:
                transition_index = len(velocities_smooth) - 1
                
            # Store full trajectory data with transition information
            reach_data.append({
                'time': time_points,
                'velocity': velocities_smooth,
                'behavior': behavior,
                'reach_idx': idx,
                'phase': 'events_full',
                'transition_index': min(transition_index, len(velocities_smooth) - 1),
                'max_time': time_points[min(transition_index, len(time_points) - 1)] if len(time_points) > 0 else 0,
                'max_velocity': velocities_smooth[min(transition_index, len(velocities_smooth) - 1)] if len(velocities_smooth) > 0 else 0
            })
            
            # Collect all velocities for color normalization
            all_velocities.extend(velocities_smooth)
            
            # Calculate path lengths for each segment
            if transition_index < len(distances):
                init_to_max_path_length = np.sum(distances[:transition_index+1])
                max_to_end_path_length = np.sum(distances[transition_index+1:]) if transition_index+1 < len(distances) else 0
            else:
                init_to_max_path_length = full_path_length
                max_to_end_path_length = 0
            
            # Print path length summary for events mode
            total_path_length = init_to_max_path_length + max_to_end_path_length
            print(f"  Path lengths: Init-to-Max={init_to_max_path_length:.2f} mm, Max-to-End={max_to_end_path_length:.2f} mm, Total={total_path_length:.2f} mm")
        
        else:
            # For heatmap and single color schemes, use extended trajectory (10 frames before init to max)
            pre_reach_frames = 10
            start_frame = max(0, reach_init - pre_reach_frames)
            traj_dist = hand_distance[start_frame:reach_max+1]
            
            # Remove NaN values
            valid_mask = ~np.isnan(traj_dist)
            if np.sum(valid_mask) < 3:
                continue  # Skip if too few valid points
                
            traj_dist_clean = traj_dist[valid_mask]
            
            # Calculate distance differences using pre-computed distance
            if allow_negative:
                distances = np.diff(traj_dist_clean)  # Use signed distance differences for velocity
                full_path_length = np.sum(np.abs(distances))  # Total path length in mm (use absolute for path length)
            else:
                distances = np.abs(np.diff(traj_dist_clean))  # Use absolute distance differences
                full_path_length = np.sum(distances)  # Total path length in mm
            
            # Convert to velocity (mm/s)
            velocities = distances / dt
            
            # Smooth velocities if requested - use moving average for significant smoothing
            if smooth_velocity and len(velocities) > smooth_window:
                try:
                    velocities_smooth = smooth_trajectory_advanced(velocities, method='moving_average', 
                                                                 window_size=smooth_window)
                except:
                    velocities_smooth = velocities
            else:
                velocities_smooth = velocities
                
            # Create time axis starting from negative time (10 frames before reach_init = time 0)
            frames_before_init = reach_init - start_frame
            start_time = -frames_before_init * dt  # Negative time for pre-reach period
            time_points = start_time + np.arange(len(velocities_smooth)) * dt
            
            # Calculate reach max time (time 0 is reach_init, so reach_max is at positive time)
            max_frame_offset = reach_max - reach_init
            max_time = max_frame_offset * dt
            
            # Store data
            reach_data.append({
                'time': time_points,
                'velocity': velocities_smooth,
                'behavior': behavior,
                'reach_idx': idx,
                'phase': 'full',
                'max_time': max_time,  # Time of reach max relative to reach init
                'max_velocity': velocities_smooth[min(max_frame_offset + frames_before_init, len(velocities_smooth) - 1)] if len(velocities_smooth) > max_frame_offset + frames_before_init else velocities_smooth[-1]
            })
            
            # Collect all velocities for color normalization
            all_velocities.extend(velocities_smooth)
            
            # Print path length summary for full trajectory mode
            print(f"  Full path length (Init-to-Max): {full_path_length:.2f} mm")
    
    # Normalize velocities for colormap if needed
    if all_velocities:
        vmin = np.nanmin(all_velocities)
        vmax = np.nanmax(all_velocities)
        print(f"Velocity range: {vmin:.2f} - {vmax:.2f} mm/s")
    else:
        print("No valid velocity data found")
        return
    
    # Setup coloring based on scheme
    if color_scheme == 'heatmap':
        colormap = cm.get_cmap(colormap)
        show_colorbar = True
        title_suffix = "(Color intensity represents velocity magnitude)"
    elif color_scheme == 'events':
        show_colorbar = False
        title_suffix = f"(Init-to-max: {init_max_color}, Max-to-end: {max_end_color})"
    else:  # single color
        show_colorbar = False
        title_suffix = f"(All trajectories: {single_color})"
    
    # Plot each reach trajectory
    for reach in reach_data:
        time_pts = reach['time']
        velocity_pts = reach['velocity']
        behavior = reach['behavior']
        phase = reach.get('phase', 'full')
        
        if color_scheme == 'heatmap':
            # Create segments for gradient coloring based on velocity
            for i in range(len(velocity_pts) - 1):
                # Normalize velocity for color mapping
                norm_vel = (velocity_pts[i] - vmin) / (vmax - vmin) if vmax > vmin else 0
                color = colormap(norm_vel)
                
                # Plot line segment
                ax.plot([time_pts[i], time_pts[i+1]], 
                       [velocity_pts[i], velocity_pts[i+1]], 
                       color=color, linewidth=2, alpha=0.8)
                       
        elif color_scheme == 'events':
            # Plot continuous line with color change at reach max
            if phase == 'events_full':
                transition_idx = reach.get('transition_index', len(velocity_pts) // 2)
                
                # Plot init-to-max segment
                if transition_idx > 0:
                    ax.plot(time_pts[:transition_idx+1], velocity_pts[:transition_idx+1], 
                           color=init_max_color, linewidth=2, alpha=0.7)
                
                # Plot max-to-end segment
                if transition_idx < len(time_pts) - 1:
                    ax.plot(time_pts[transition_idx:], velocity_pts[transition_idx:], 
                           color=max_end_color, linewidth=2, alpha=0.7)
            else:
                # Fallback for any remaining old-style data
                if phase == 'init_to_max':
                    color = init_max_color
                elif phase == 'max_to_end':
                    color = max_end_color
                else:
                    color = single_color
                ax.plot(time_pts, velocity_pts, color=color, linewidth=2, alpha=0.7)
            
        else:  # single color scheme
            ax.plot(time_pts, velocity_pts, color=single_color, linewidth=2, alpha=0.7)
    
    # Plot reach max markers if requested
    if mark_reach_max:
        reach_max_times = []
        reach_max_velocities = []
        
        for reach in reach_data:
            if 'max_time' in reach and 'max_velocity' in reach:
                reach_max_times.append(reach['max_time'])
                reach_max_velocities.append(reach['max_velocity'])
        
        if reach_max_times:
            ax.scatter(reach_max_times, reach_max_velocities, 
                      marker=max_marker, s=max_marker_size, 
                      color=max_marker_color, edgecolors='white', linewidth=1,
                      zorder=10, label='Reach Max Points')
    
    # Calculate and plot averages
    success_velocities = []
    fail_velocities = []
    
    for reach in reach_data:
        if reach['behavior'] == 'grabbed':
            success_velocities.append(reach['velocity'])
        elif reach['behavior'] == 'dropped':
            fail_velocities.append(reach['velocity'])
    
    # Add average velocity lines (optional)
    if show_averages and success_velocities:
        # Calculate average successful reach velocity profile
        max_length = max(len(v) for v in success_velocities)
        success_avg = np.full(max_length, np.nan)
        for i in range(max_length):
            values_at_i = [v[i] for v in success_velocities if i < len(v)]
            if values_at_i:
                success_avg[i] = np.nanmean(values_at_i)
        
        time_avg = np.arange(len(success_avg)) * dt
        ax.plot(time_avg, success_avg, 'g-', linewidth=3, alpha=0.9, 
                label=f'Avg Successful (n={len(success_velocities)})')
    
    if show_averages and fail_velocities:
        # Calculate average failed reach velocity profile  
        max_length = max(len(v) for v in fail_velocities)
        fail_avg = np.full(max_length, np.nan)
        for i in range(max_length):
            values_at_i = [v[i] for v in fail_velocities if i < len(v)]
            if values_at_i:
                fail_avg[i] = np.nanmean(values_at_i)
                
        time_avg = np.arange(len(fail_avg)) * dt
        ax.plot(time_avg, fail_avg, 'r-', linewidth=3, alpha=0.9, 
                label=f'Avg Failed (n={len(fail_velocities)})')
    
    # Add custom legend entries for events coloring
    if color_scheme == 'events':
        from matplotlib.lines import Line2D
        custom_lines = [
            Line2D([0], [0], color=init_max_color, lw=2, label='Init to Max'),
            Line2D([0], [0], color=max_end_color, lw=2, label='Max to End')
        ]
        if show_averages and (success_velocities or fail_velocities):
            # Combine with average lines if shown
            ax.legend(handles=ax.get_legend().get_lines() + custom_lines if ax.get_legend() else custom_lines)
        else:
            ax.legend(handles=custom_lines)
    
    # Formatting
    ax.set_xlabel('Time (seconds, t=0 is reach init)', fontsize=12)
    ax.set_ylabel('Velocity (mm/s)', fontsize=12) 
    ax.set_title(f'Reach Velocity Profiles\n{title_suffix}', fontsize=14)
    ax.grid(True, alpha=0.3)
    
    # Add legend if not already added
    if color_scheme != 'events' and show_averages and (success_velocities or fail_velocities):
        ax.legend()
    
    # Add colorbar for heatmap
    if show_colorbar:
        sm = plt.cm.ScalarMappable(cmap=colormap, norm=plt.Normalize(vmin=vmin, vmax=vmax))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, shrink=0.8)
        cbar.set_label('Velocity (mm/s)', rotation=270, labelpad=15)
    
    # Save plot
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Velocity plot saved to: {save_path}")
    
    # Count reaches by phase for events mode
    if color_scheme == 'events':
        events_full_count = len([r for r in reach_data if r.get('phase') == 'events_full'])
        old_init_max_count = len([r for r in reach_data if r.get('phase') == 'init_to_max'])
        old_max_end_count = len([r for r in reach_data if r.get('phase') == 'max_to_end'])
        
        if events_full_count > 0:
            print(f"Processed {events_full_count} continuous reach trajectories with color transitions")
        else:
            print(f"Processed {old_init_max_count} init-to-max segments and {old_max_end_count} max-to-end segments")
    else:
        reach_count = len(reach_data)
        success_count = len(success_velocities)
        fail_count = len(fail_velocities)
        print(f"Processed {reach_count} reaches ({success_count} successful, {fail_count} failed)")

def main():

    # # Extract indices from curated data
    # reach_ndx = 2  # Example reach index, can be adjusted
    # indices = extract_indices(curated_path, reachndx=reach_ndx)
    
    # # Process 3D plot data (mm data)
    # data_mm = pd.read_hdf(data_path_mm)
    # is_dlc_mm = 'DLC' in data_path_mm
    # scorer_mm = data_mm.columns.levels[0][0] if is_dlc_mm else None
    # succ_trajectories, fail_trajectories = get_3d_trajectories(data_mm, curated_path, is_dlc_mm, scorer_mm)
    
    # # Process video overlay data (pixel data)
    # data_pixels = pd.read_hdf(data_path_pixels)
    # is_dlc_pixels = 'DLC' in data_path_pixels
    # scorer_pixels = data_pixels.columns.levels[0][0] if is_dlc_pixels else None
    # hand, pellet = get_trajectory_points(data_pixels, indices, is_dlc_pixels, scorer_pixels)
    
    # # Create plots
    # plot_3d_hand_trajectories([succ_trajectories, fail_trajectories], 
    #                           os.path.join(save_path, f'{id}_3d_reaches.png'))
    
    # plot_reach_trajectories_with_video(hand, pellet, indices, vid_path,
    #                                   os.path.join(save_path, f'{id}_overlayed_reach_trajectory_row{reach_ndx-2}.png'))
    
    # # Create single reach overlay plot
    # plot_single_reach_overlay(vid_path, curated_path, reach_ndx, data_path_pixels,
    #                          os.path.join(save_path, f'{id}_single_reach_overlay_row{reach_ndx}.png'))
    
    # Simplified path configuration
    base_data_dir = r"Z:\PHYS\ChristieLab\Data\MSP_Z\Reach_Training\2025"
    # base_curator_dir = r"C:\Users\reynoben\Documents\Curators\testSole"
    
    # # Session details
    # date = "20251118"
    # subject = "christie2P"
    # session = "session001"
    # target_frame = 137220  # Frame number to analyze (0-based indexing)
    
    # # date = "20251118"
    # # subject = "christie2P"
    # # session = "session001"
    # # target_frame = 269100  # Frame number to analyze (0-based indexing)
    
    # # date = "20251120"
    # # subject = "christie2P"
    # # session = "session004"
    # # target_frame = 207418  # Frame number to analyze (0-based indexing)
    
    
    dlc_model = "DLC_resnet50_Apr2025Apr25shuffle1_1030000"
    # curator_suffix = "testSole"

    # base_data_dir = r"Z:\PHYS\ChristieLab\Data\ReachingData\CompressedData"
    base_curator_dir = r"C:\Users\reynoben\Documents\Curators\testSole"
    
    # Session details
    date = "20251124"
    subject = "christie2P"
    session = "session001"
    target_frame = 33630 # Frame number to analyze (0-based indexing)
    
    # date = "20251118"
    # subject = "christie2P"
    # session = "session001"
    # target_frame = 269100  # Frame number to analyze (0-based indexing)
    
    # date = "20251120"
    # subject = "christie2P"
    # session = "session004"
    # target_frame = 207418  # Frame number to analyze (0-based indexing)
    
    
    # dlc_model = "DLC_resnet50_Reach2PDec5shuffle1_1030000"
    curator_suffix = "testSole"
    
    session_id = f"{date}_{subject}_{session}"
    session_dir = os.path.join(base_data_dir, date, subject, session)
    
    vid_path = os.path.join(session_dir, f"{session_id}_sideCam-0000.mp4")
    data_path_mm = os.path.join(session_dir, f"{session_id}_filt_data.h5")
    data_path_pixels = os.path.join(session_dir, f"{session_id}_sideCam-0000{dlc_model}.h5")
    curated_path = os.path.join(base_curator_dir, f"{session_id}_{curator_suffix}.xlsx")
    id = session_id
    
    save_path = r"Z:\PHYS\ChristieLab\Data\BR\Lab-Projects\ChristieGrant_Figs"
    
    # Example: Create reach end overlay for specific frame

    # reach_end_overlay(
    #     vid_path=vid_path,
    #     data_path_mm=data_path_mm,
    #     pixel_data_path=data_path_pixels,
    #     curated_path=curated_path,
    #     frame_number=target_frame,
    #     save_path=os.path.join(save_path, f'{id}_reach_end_overlay_frame{target_frame}'),
    #     export_type='png',  # 'png', 'eps', 'svg', 'pdf', etc.
    #     smooth_polyorder=3,
    #     smooth_window=11,
    #     # override_end_frame=207478,
    #     plot_pellet_trajectory=True
    # )
    
    # Example: Create velocity plots with different coloring schemes

    
    # Events coloring (init-to-max vs max-to-end phases)
    plot_reach_velocity(
        data_path_mm=data_path_mm,
        curated_path=curated_path,
        save_path=os.path.join(save_path, f'{id}_reach_velocity_events.png'),
        frame_rate=150.0,  # Correct frame rate
        smooth_velocity=True,
        smooth_window=15,  # Larger window for significant smoothing with moving average
        color_scheme='events',
        mark_reach_max=True,
        max_marker='*',
        max_marker_size=100,
        max_marker_color='black',
        show_averages=False
    )
    

if __name__ == "__main__":
    main()
