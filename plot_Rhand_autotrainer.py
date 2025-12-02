# Script to plot R_Hand trajectories for reach-training grant
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from mpl_toolkits.mplot3d import Axes3D
from scipy import interpolate
from scipy.ndimage import gaussian_filter1d, median_filter
import cv2
from scipy.signal import savgol_filter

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

def smooth_trajectory_savgol(trajectory, window_length=11, polyorder=3):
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

def plot_single_reach_overlay_autotrainer(vid_path, curated_path, row_ndx, data_path_mm, pixel_data_path, save_path, export_type='png', tag=None, gamma=1.0, sharpen=False, sharpen_method="kernel"):
    """
    Overlay trajectories at different points of reach trajectories for autotrainer data.
    
    Args:
        vid_path: Path to video file
        curated_path: Path to curator Excel file
        row_ndx: Row number or list of row numbers to use from curator file (1-based indexing)
        data_path_mm: Path to H5 file with 3D mm data (autotrainer format)
        pixel_data_path: Path to pixel data file (for DLC data with hand categories) - REQUIRED
        save_path: Path to save the output figure (for single row) or directory (for multiple rows)
        export_type: File format for exported figure ('png', 'svg', etc.)
        tag: Optional tag to append to filename
        gamma: Gamma correction factor (default=1.0, >1.0 brightens, <1.0 darkens)
        sharpen: Whether to apply sharpening filter to improve image clarity (default=False)
        sharpen_method: Sharpening method - "kernel" (convolution) or "gaussian" (unsharp mask)
        
    Note:
        Row indexing uses 1-based numbering (row 1 = first row in Excel file).
        This matches Excel's row numbering convention.
    """
    # Load curator data
    curated_data = pd.read_excel(curated_path)
    
    # Handle single or multiple row indices
    if isinstance(row_ndx, (list, tuple)):
        row_indices = row_ndx
        process_multiple = True
    else:
        row_indices = [row_ndx]
        process_multiple = False
    
    # Load pixel data and collapse hand categories using likelihood (load once for all rows)
    data = pd.read_hdf(pixel_data_path)
    
    # Debug: Print data structure (simplified) - only once
    if len(row_indices) > 0:
        print(f"Data columns nlevels: {data.columns.nlevels}")
        if hasattr(data.columns, 'levels') and data.columns.nlevels > 0:
            for i in range(data.columns.nlevels):
                print(f"Level {i}: {list(data.columns.levels[i])}")
    
    is_dlc = 'DLC' in pixel_data_path or (hasattr(data.columns, 'levels') and data.columns.nlevels > 1)
    
    # Extract hand coordinates (do this once for all trajectories)
    if is_dlc and hasattr(data.columns, 'levels') and data.columns.nlevels > 1:
        scorer = data.columns.levels[0][0]
        
        # Check the structure - if it's 2 levels with coordinates, it might be a single bodypart
        if data.columns.nlevels == 2 and 'likelihood' in data.columns.levels[1]:
            # This is a single bodypart DLC file - use it directly
            print(f"Single bodypart DLC format detected")
            x2keep = data[scorer]['x'].values
            y2keep = data[scorer]['y'].values
        else:
            # Multi-bodypart format, need to find categories
            # Debug: Print all available categories in the data
            print(f"All available categories in data: {list(data.columns.levels[1])}")
            
            # Try right hand categories first, then fall back to existing categories
            rh_categories = ['RH_flat', 'RH_spread', 'RH_grab']
            available_rh_cats = [cat for cat in rh_categories if cat in data.columns.levels[1]]
            
            if available_rh_cats:
                all_categories = available_rh_cats
            else:
                # Fall back to the specified categories
                all_categories = ['SdH_Flat', 'SdH_Spread', 'SdH_Grab', 'FtH_Reach', 'FtH_Grasp']
                available_cats = [cat for cat in all_categories if cat in data.columns.levels[1]]
                all_categories = available_cats
                
                # If still no categories found, try common variations
                if not all_categories:
                    common_hand_categories = ['Hand', 'R_Hand', 'RHand', 'hand', 'rhand', 'Rhand']
                    available_common = [cat for cat in common_hand_categories if cat in data.columns.levels[1]]
                    all_categories = available_common
            
            # Collapse all right hand categories into single right hand object
            print(f"Available categories: {all_categories}")
            
            if len(all_categories) == 0:
                raise ValueError("No valid hand categories found in the data")
            elif len(all_categories) == 1:
                # Only one category available, use it directly
                cat = all_categories[0]
                x2keep = data[scorer][cat]['x'].values
                y2keep = data[scorer][cat]['y'].values
                print(f"Using single category: {cat}")
            else:
                # Multiple categories available, use likelihood-based selection
                likelihood_array = np.array([data[scorer][cat]['likelihood'].values for cat in all_categories]).T
                x_array = np.array([data[scorer][cat]['x'].values for cat in all_categories]).T
                y_array = np.array([data[scorer][cat]['y'].values for cat in all_categories]).T
                
                print(f"Likelihood array shape: {likelihood_array.shape}")
                col_index = np.argmax(likelihood_array, axis=1)
                row_index = np.arange(len(data))
                x2keep = x_array[row_index, col_index]
                y2keep = y_array[row_index, col_index]
                print(f"Using likelihood-based selection from {len(all_categories)} categories")
    else:
        # Non-DLC pixel data format
        x2keep = data['Hand']['x'].values
        y2keep = data['Hand']['y'].values
    
    # Process each row index (convert from 1-based to 0-based indexing)
    for idx, current_row_idx in enumerate(row_indices):
        # Convert from 1-based to 0-based indexing for pandas
        pandas_row_idx = current_row_idx - 1
        
        print(f"\n=== Processing row {current_row_idx} (pandas index {pandas_row_idx}) ({idx+1}/{len(row_indices)}) ===")
        
        # Extract indices for this row
        row = curated_data.iloc[pandas_row_idx]
        indices = {
            'init': int(row['reachInit']),
            'max': int(row['reachMax']),
            'end': int(row['reachEnd'])
        }
        
        # Debug: Print frame indices being used
        print(f"Frame indices - Init: {indices['init']}, Max: {indices['max']}, End: {indices['end']}")
        
        # Determine save path for this row
        if process_multiple:
            if os.path.isdir(save_path):
                if tag is not None:
                    current_save_path = os.path.join(save_path, f'single_reach_overlay_row{current_row_idx}_{tag}.{export_type}')
                else:
                    current_save_path = os.path.join(save_path, f'single_reach_overlay_row{current_row_idx}.{export_type}')
            else:
                # save_path is a template, add row index to filename
                base_path, ext = os.path.splitext(save_path)
                if tag is not None:
                    current_save_path = f"{base_path}_row{current_row_idx}_{tag}.{export_type}"
                else:
                    current_save_path = f"{base_path}_row{current_row_idx}.{export_type}"
        else:
            # For single row, replace extension with export_type
            base_path, ext = os.path.splitext(save_path)
            if tag is not None:
                current_save_path = f"{base_path}_{tag}.{export_type}"
            else:
                current_save_path = f"{base_path}.{export_type}"
        
        # Create the overlay for this row
        _create_single_overlay(vid_path, indices, x2keep, y2keep, current_save_path, gamma, sharpen, sharpen_method)

def _create_single_overlay(vid_path, indices, x2keep, y2keep, save_path, gamma=1.0, sharpen=False, sharpen_method="kernel"):
    """
    Helper function to create a single overlay figure.
    
    Args:
        vid_path: Path to video file
        indices: Dictionary with frame indices for 'init', 'max', 'end'
        x2keep, y2keep: Coordinates arrays for trajectory
        save_path: Path to save the output figure
        gamma: Gamma correction factor (default=1.0, >1.0 brightens, <1.0 darkens)
        sharpen: Whether to apply sharpening filter to improve image clarity (default=False)
        sharpen_method: Sharpening method - "kernel" (convolution) or "gaussian" (unsharp mask)
    """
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
        
        # Debug: Print which frame is being processed
        print(f"Processing {phase} phase at frame {frame_idx}")
        
        # Get and display video frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            print(f"Warning: Could not read frame {frame_idx} for phase {phase}")
            ax.set_title(f"Frame {frame_idx} not found")
            ax.axis('off')
            continue
        
        # Apply image processing (gamma correction and/or sharpening)
        frame = process_frame(frame, gamma=gamma, sharpen=sharpen, sharpen_method=sharpen_method)
        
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
            x_smooth = smooth_trajectory_savgol(init_to_max_x)
            y_smooth = smooth_trajectory_savgol(init_to_max_y)
            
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
            x_smooth1 = smooth_trajectory_savgol(init_to_max_x)
            y_smooth1 = smooth_trajectory_savgol(init_to_max_y)
            ax.plot(x_smooth1, y_smooth1, color='orange', linewidth=2, zorder=2)
            
            # Trajectory from max to end
            max_to_end_x = x2keep[indices['max']:indices['end']+1]
            max_to_end_y = y2keep[indices['max']:indices['end']+1]
            x_smooth2 = smooth_trajectory_savgol(max_to_end_x)
            y_smooth2 = smooth_trajectory_savgol(max_to_end_y)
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

def create_reach_trajectory_video(vid_path, curated_path, row_ndx, data_path_mm, pixel_data_path, save_path, fps=10, style="simple", gamma=1.0, sharpen=False, sharpen_method="kernel"):
    """
    Create a video with right hand overlay and optional trailing trajectory for reach trajectories.
    
    Args:
        vid_path: Path to input video file
        curated_path: Path to curator Excel file
        row_ndx: Row number or list of row numbers to use from curator file (1-based indexing)
        data_path_mm: Path to H5 file with 3D mm data (autotrainer format)
        pixel_data_path: Path to pixel data file (for DLC data with hand categories) - REQUIRED
        save_path: Path to save the output video (for single row) or directory (for multiple rows)
        fps: Frames per second for output video
        style: Video style - "simple" (hand overlay only) or "trail" (hand overlay + trailing trajectory)
        gamma: Gamma correction factor (default=1.0, >1.0 brightens, <1.0 darkens)
        sharpen: Whether to apply sharpening filter to improve image clarity (default=False)
        sharpen_method: Sharpening method - "kernel" (convolution) or "gaussian" (unsharp mask)
        
    Note:
        Row indexing uses 1-based numbering (row 1 = first row in Excel file).
        Creates video from reachInit to reachEnd with hand overlay.
        If style="trail", also shows trailing trajectory of previous frames.
    """
    # Load curator data
    curated_data = pd.read_excel(curated_path)
    
    # Handle single or multiple row indices
    if isinstance(row_ndx, (list, tuple)):
        row_indices = row_ndx
        process_multiple = True
    else:
        row_indices = [row_ndx]
        process_multiple = False
    
    # Load pixel data and extract hand coordinates (do this once for all trajectories)
    data = pd.read_hdf(pixel_data_path)
    
    # Debug: Print data structure (simplified) - only once
    if len(row_indices) > 0:
        print(f"Data columns nlevels: {data.columns.nlevels}")
        if hasattr(data.columns, 'levels') and data.columns.nlevels > 0:
            for i in range(data.columns.nlevels):
                print(f"Level {i}: {list(data.columns.levels[i])}")
    
    is_dlc = 'DLC' in pixel_data_path or (hasattr(data.columns, 'levels') and data.columns.nlevels > 1)
    
    # Extract hand coordinates (same logic as overlay function)
    if is_dlc and hasattr(data.columns, 'levels') and data.columns.nlevels > 1:
        scorer = data.columns.levels[0][0]
        
        if data.columns.nlevels == 2 and 'likelihood' in data.columns.levels[1]:
            print(f"Single bodypart DLC format detected")
            x2keep = data[scorer]['x'].values
            y2keep = data[scorer]['y'].values
        else:
            print(f"All available categories in data: {list(data.columns.levels[1])}")
            
            # Try right hand categories first
            rh_categories = ['RH_flat', 'RH_spread', 'RH_grab']
            available_rh_cats = [cat for cat in rh_categories if cat in data.columns.levels[1]]
            
            if available_rh_cats:
                all_categories = available_rh_cats
            else:
                all_categories = ['SdH_Flat', 'SdH_Spread', 'SdH_Grab', 'FtH_Reach', 'FtH_Grasp']
                available_cats = [cat for cat in all_categories if cat in data.columns.levels[1]]
                all_categories = available_cats
                
                if not all_categories:
                    common_hand_categories = ['Hand', 'R_Hand', 'RHand', 'hand', 'rhand', 'Rhand']
                    available_common = [cat for cat in common_hand_categories if cat in data.columns.levels[1]]
                    all_categories = available_common
            
            print(f"Available categories: {all_categories}")
            
            if len(all_categories) == 0:
                raise ValueError("No valid hand categories found in the data")
            elif len(all_categories) == 1:
                cat = all_categories[0]
                x2keep = data[scorer][cat]['x'].values
                y2keep = data[scorer][cat]['y'].values
                print(f"Using single category: {cat}")
            else:
                likelihood_array = np.array([data[scorer][cat]['likelihood'].values for cat in all_categories]).T
                x_array = np.array([data[scorer][cat]['x'].values for cat in all_categories]).T
                y_array = np.array([data[scorer][cat]['y'].values for cat in all_categories]).T
                
                print(f"Likelihood array shape: {likelihood_array.shape}")
                col_index = np.argmax(likelihood_array, axis=1)
                row_index = np.arange(len(data))
                x2keep = x_array[row_index, col_index]
                y2keep = y_array[row_index, col_index]
                print(f"Using likelihood-based selection from {len(all_categories)} categories")
    else:
        x2keep = data['Hand']['x'].values
        y2keep = data['Hand']['y'].values
    
    # Process each row index
    for idx, current_row_idx in enumerate(row_indices):
        # Convert from 1-based to 0-based indexing for pandas
        pandas_row_idx = current_row_idx - 1
        
        print(f"\n=== Creating video for row {current_row_idx} (pandas index {pandas_row_idx}) ({idx+1}/{len(row_indices)}) ===")
        
        # Extract indices for this row
        row = curated_data.iloc[pandas_row_idx]
        indices = {
            'init': int(row['reachInit']),
            'max': int(row['reachMax']),
            'end': int(row['reachEnd'])
        }
        
        print(f"Frame indices - Init: {indices['init']}, Max: {indices['max']}, End: {indices['end']}")
        
        # Determine save path for this row
        if process_multiple:
            if os.path.isdir(save_path):
                current_save_path = os.path.join(save_path, f'reach_trajectory_video_row{current_row_idx}.mp4')
            else:
                base_path, ext = os.path.splitext(save_path)
                current_save_path = f"{base_path}_row{current_row_idx}.mp4"
        else:
            current_save_path = save_path
        
        # Create the video for this row
        _create_trajectory_video(vid_path, indices, x2keep, y2keep, current_save_path, fps, style, gamma, sharpen, sharpen_method)

def _create_trajectory_video(vid_path, indices, x2keep, y2keep, save_path, fps, style, gamma=1.0, sharpen=False, sharpen_method="kernel"):
    """
    Helper function to create a single trajectory video.
    
    Args:
        vid_path: Path to video file
        indices: Dictionary with frame indices for 'init', 'max', 'end'
        x2keep, y2keep: Coordinates arrays for trajectory
        save_path: Path to save the output video
        fps: Frames per second for output video
        style: Video style - "simple" or "trail"
        gamma: Gamma correction factor (default=1.0, >1.0 brightens, <1.0 darkens)
        sharpen: Whether to apply sharpening filter to improve image clarity (default=False)
        sharpen_method: Sharpening method - "kernel" (convolution) or "gaussian" (unsharp mask)
    """
    # Open input video
    cap = cv2.VideoCapture(vid_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {vid_path}")
        return
    
    # Get video properties
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"Input video: {width}x{height} @ {original_fps} fps")
    print(f"Output video: {width}x{height} @ {fps} fps")
    
    # Set up video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(save_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        print(f"Error: Could not open video writer for {save_path}")
        cap.release()
        return
    
    # Process frames from init to end
    total_frames = indices['end'] - indices['init'] + 1
    print(f"Processing {total_frames} frames from {indices['init']} to {indices['end']}")
    
    for frame_idx in range(indices['init'], indices['end'] + 1):
        # Set frame position
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        
        if not ret:
            print(f"Warning: Could not read frame {frame_idx}")
            continue
        
        # Apply image processing (gamma correction and/or sharpening)
        frame = process_frame(frame, gamma=gamma, sharpen=sharpen, sharpen_method=sharpen_method)
        
        # Get current hand position
        current_x = x2keep[frame_idx]
        current_y = y2keep[frame_idx]
        
        # Draw trailing trajectory (all frames up to current) - only if style is "trail"
        if style == "trail" and frame_idx > indices['init']:
            # Get trajectory from init to current frame
            trail_start = indices['init']
            trail_end = frame_idx
            
            trail_x = x2keep[trail_start:trail_end+1]
            trail_y = y2keep[trail_start:trail_end+1]
            
            # Smooth the trajectory
            if len(trail_x) > 3:
                trail_x_smooth = smooth_trajectory_savgol(trail_x)
                trail_y_smooth = smooth_trajectory_savgol(trail_y)
            else:
                trail_x_smooth = trail_x
                trail_y_smooth = trail_y
            
            # Draw trajectory line with fading effect
            for i in range(len(trail_x_smooth) - 1):
                # Calculate alpha based on position in trajectory (more recent = more opaque)
                alpha = 0.3 + 0.7 * (i / len(trail_x_smooth))
                color_intensity = int(255 * alpha)
                
                pt1 = (int(trail_x_smooth[i]), int(trail_y_smooth[i]))
                pt2 = (int(trail_x_smooth[i+1]), int(trail_y_smooth[i+1]))
                
                # Draw line segment in orange with varying intensity
                cv2.line(frame, pt1, pt2, (0, 165, 255), 2)  # Orange in BGR
        
        # Draw current hand position as a circle (3x smaller than original)
        if not (np.isnan(current_x) or np.isnan(current_y)):
            center = (int(current_x), int(current_y))
            
            # Draw filled circle (blue) - reduced from 8 to ~3 pixels (8/3 ≈ 2.7, rounded to 3)
            cv2.circle(frame, center, 3, (255, 0, 0), -1)  # Blue filled circle
            # Draw outline (black) - reduced thickness from 2 to 1
            cv2.circle(frame, center, 3, (0, 0, 0), 1)     # Black outline
        
        # No frame counter text (removed as requested)
        
        # Write frame to output video
        out.write(frame)
        
        # Progress indicator
        frame_relative = frame_idx - indices['init']
        if (frame_relative + 1) % 10 == 0 or frame_relative + 1 == total_frames:
            print(f"Processed {frame_relative + 1}/{total_frames} frames")
    
    # Release resources
    cap.release()
    out.release()
    
    print(f"Trajectory video saved to: {save_path}")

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
        margin_x = (x_max - x_min) * 0.1 - 2
        margin_y = (y_max - y_min) * 0.1
        margin_z = (z_max - z_min) * 0.1 + 12
        
        arrow_x = x_min + margin_x
        arrow_y = y_min + margin_y  # Bottom position (min Y)
        arrow_z = z_min + margin_z  # Bottom position (min Z)
        
        # Arrow length is exactly 1mm for scale reference
        arrow_length = 1.0  # 1mm arrows for scale reference
        
        # X arrow (red) - exactly 1mm in X direction
        ax.quiver(arrow_x, arrow_y, arrow_z, arrow_length, 0, 0, color='red', arrow_length_ratio=0.1, linewidth=3)
        ax.text(arrow_x + arrow_length * 1.1, arrow_y, arrow_z, 'X', color='red', fontsize=12, fontweight='bold')
        
        # Y arrow (green) - exactly 1mm in Y direction
        ax.quiver(arrow_x, arrow_y, arrow_z, 0, arrow_length, 0, color='green', arrow_length_ratio=0.1, linewidth=3)
        ax.text(arrow_x, arrow_y + arrow_length * 1.1, arrow_z, 'Y', color='green', fontsize=12, fontweight='bold')
        
        # Z arrow (blue) - exactly 1mm in Z direction (pointing down)
        ax.quiver(arrow_x, arrow_y, arrow_z, 0, 0, -arrow_length, color='blue', arrow_length_ratio=0.1, linewidth=3)
        ax.text(arrow_x, arrow_y, arrow_z - arrow_length * 1.1, 'Z', color='blue', fontsize=12, fontweight='bold')
        
        # Add "1mm" label at the intersection of the arrows
        ax.text(arrow_x - 0.5, arrow_y - 0.5, arrow_z + 0.5, '1mm', 
               fontsize=10, fontweight='bold', color='black',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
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
        
        # Arrow length is exactly 1mm for scale reference
        arrow_length = 1.0  # 1mm arrows for scale reference
        
        # X arrow (red) - exactly 1mm in X direction
        ax.arrow(arrow_x, arrow_y, arrow_length, 0, head_width=arrow_length*0.1, 
                head_length=arrow_length*0.1, fc='red', ec='red', linewidth=3)
        ax.text(arrow_x + arrow_length * 1.1, arrow_y, 'X', color='red', fontsize=12, fontweight='bold', ha='center', va='center')
        
        # Z arrow (blue) - exactly 1mm in Z direction (pointing down)
        ax.arrow(arrow_x, arrow_y, 0, -arrow_length, head_width=arrow_length*0.1, 
                head_length=arrow_length*0.1, fc='blue', ec='blue', linewidth=3)
        ax.text(arrow_x, arrow_y - arrow_length * 1.1, 'Z', color='blue', fontsize=12, fontweight='bold', ha='center', va='center')
    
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
        window_length = kwargs.get('window_length', min(11, len(valid_trajectory) // 4 * 2 + 1))
        if window_length < 3:
            window_length = 3
        if window_length % 2 == 0:
            window_length += 1
        window_length = min(window_length, len(valid_trajectory))
        polyorder = min(kwargs.get('polyorder', 3), window_length - 1)
        smoothed = savgol_filter(valid_trajectory, window_length, polyorder)
        
    elif method == 'gaussian':
        sigma = kwargs.get('sigma', 2.0)
        smoothed = gaussian_filter1d(valid_trajectory, sigma)
        
    elif method == 'median':
        kernel_size = kwargs.get('kernel_size', 5)
        kernel_size = min(kernel_size, len(valid_trajectory))
        if kernel_size % 2 == 0:
            kernel_size -= 1
        smoothed = median_filter(valid_trajectory, size=kernel_size)
        
    elif method == 'moving_average':
        window_size = kwargs.get('window_size', 5)
        window_size = min(window_size, len(valid_trajectory))
        smoothed = np.convolve(valid_trajectory, np.ones(window_size)/window_size, mode='same')
        
    elif method == 'spline':
        from scipy.interpolate import UnivariateSpline
        x = np.arange(len(valid_trajectory))
        spline_factor = kwargs.get('spline_factor', None)
        if spline_factor is None:
            spline_factor = len(valid_trajectory) * 0.1
        spline = UnivariateSpline(x, valid_trajectory, s=spline_factor)
        smoothed = spline(x)
            
    else:
        smoothed = valid_trajectory
    
    # Reconstruct full trajectory with smoothed values
    result = trajectory.copy()
    result[valid_mask] = smoothed
    
    return result

def plot_reach_velocity(data_path_mm, curated_path, save_path, frame_rate=150.0, smooth_velocity=True, smooth_window=5, 
                        color_scheme='heatmap', colormap='viridis', single_color='blue', init_max_color='blue', max_end_color='yellow',
                        show_averages=False, mark_reach_max=True, max_marker='*', max_marker_size=50, max_marker_color='black',
                        allow_negative=True):
    """
    Plot velocity profiles for reach trajectories using 3D distance data.
    Adapted for autotrainer data structure.
    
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
    
    # Autotrainer data structure - check for different possible column structures
    try:
        if isinstance(mm_data.columns, pd.MultiIndex):
            # Multi-level columns (DLC style)
            scorer = mm_data.columns.levels[0][0]
            print(f"DLC-style data detected, using scorer: {scorer}")
            # Try different hand column names
            if 'Hand' in mm_data[scorer].columns.levels[0]:
                hand_x = mm_data[scorer]['Hand']['x'].values
                hand_y = mm_data[scorer]['Hand']['y'].values
                hand_z = mm_data[scorer]['Hand']['z'].values
            elif 'RightHand' in mm_data[scorer].columns.levels[0]:
                hand_x = mm_data[scorer]['RightHand']['x'].values
                hand_y = mm_data[scorer]['RightHand']['y'].values
                hand_z = mm_data[scorer]['RightHand']['z'].values
            else:
                # Use the first available bodypart
                bodypart = mm_data[scorer].columns.levels[0][0]
                hand_x = mm_data[scorer][bodypart]['x'].values
                hand_y = mm_data[scorer][bodypart]['y'].values
                hand_z = mm_data[scorer][bodypart]['z'].values
                print(f"Using bodypart: {bodypart}")
        else:
            # Simple column structure
            print("Simple column structure detected")
            hand_x = mm_data['Hand_x'].values if 'Hand_x' in mm_data.columns else mm_data.iloc[:, 0].values
            hand_y = mm_data['Hand_y'].values if 'Hand_y' in mm_data.columns else mm_data.iloc[:, 1].values
            hand_z = mm_data['Hand_z'].values if 'Hand_z' in mm_data.columns else mm_data.iloc[:, 2].values
    except Exception as e:
        print(f"Error accessing hand coordinates: {e}")
        print("Available columns:", mm_data.columns.tolist())
        return
    
    # Calculate 3D distance from origin for each frame
    hand_distance = np.sqrt(hand_x**2 + hand_y**2 + hand_z**2)
    print(f"Calculated distance array shape: {hand_distance.shape}")
    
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
                init_to_max_path_length = np.sum(np.abs(distances[:transition_index+1]))
                max_to_end_path_length = np.sum(np.abs(distances[transition_index+1:])) if transition_index+1 < len(distances) else 0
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
        colormap_obj = cm.get_cmap(colormap)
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
                color = colormap_obj(norm_vel)
                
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
        sm = plt.cm.ScalarMappable(cmap=colormap_obj, norm=plt.Normalize(vmin=vmin, vmax=vmax))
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
    """
    Example usage of the plotting functions with simplified session configuration.
    """
   
    # Simplified path configuration (similar to createFigs.py)
    base_data_dir = r"Z:\PHYS\ChristieLab\Data\ReachingData\CompressedData"
    base_curator_dir = r"C:\Users\reynoben\Documents\Curators\michelle-fixed-cam"
    
    # Session details - easily change these for different sessions
    date = "20251105"
    subject = "christielab09"
    session = "session004"
    dlc_model = "DLC_resnet50_JetNet1Nov18shuffle1_1030000"
    curator_suffix = "michelle-fixed-cam"
    
    session_id = f"{date}_{subject}_{session}"
    session_dir = os.path.join(base_data_dir, date, subject, session)
    
    vid_path = os.path.join(session_dir, f"{session_id}_left.mp4")
    data_path_mm = os.path.join(session_dir, f"{session_id}_filtered3D.h5")
    data_path_pixels = os.path.join(session_dir, f"{session_id}_left{dlc_model}.h5")
    curated_path = os.path.join(base_curator_dir, f"{session_id}_{curator_suffix}.xlsx")
    save_dir = base_curator_dir
    
    print(f"Session: {session_id}")
    print(f"Data paths:")
    print(f"  Video: {vid_path}")
    print(f"  3D MM data: {data_path_mm}")
    print(f"  Pixel data: {data_path_pixels}")
    print(f"  Curated data: {curated_path}")
    print(f"  Save directory: {save_dir}")
    
    # Example: Create velocity plots with different coloring schemes
    print("\nCreating velocity plots...")
    
    # Events coloring (init-to-max vs max-to-end phases)
    plot_reach_velocity(
        data_path_mm=data_path_mm,
        curated_path=curated_path,
        save_path=os.path.join(save_dir, f'{session_id}_reach_velocity_events.png'),
        frame_rate=150.0,  # Correct frame rate for autotrainer data
        smooth_velocity=True,
        smooth_window=15,  # Larger window for significant smoothing with moving average
        color_scheme='events',
        mark_reach_max=True,
        max_marker='*',
        max_marker_size=100,
        max_marker_color='black',
        show_averages=False,
        allow_negative=True  # Allow negative velocities for directional information
    )
    
    # Heatmap coloring (velocity magnitude)
    plot_reach_velocity(
        data_path_mm=data_path_mm,
        curated_path=curated_path,
        save_path=os.path.join(save_dir, f'{session_id}_reach_velocity_heatmap.png'),
        frame_rate=150.0,
        smooth_velocity=True,
        smooth_window=10,
        color_scheme='heatmap',
        colormap='viridis',
        mark_reach_max=True,
        max_marker='*',
        max_marker_size=80,
        max_marker_color='white',
        show_averages=False,
        allow_negative=True
    )
    
    # Single color (for simple visualization)
    plot_reach_velocity(
        data_path_mm=data_path_mm,
        curated_path=curated_path,
        save_path=os.path.join(save_dir, f'{session_id}_reach_velocity_single.png'),
        frame_rate=150.0,
        smooth_velocity=True,
        smooth_window=5,
        color_scheme='single',
        single_color='blue',
        mark_reach_max=True,
        max_marker='o',
        max_marker_size=60,
        max_marker_color='red',
        show_averages=True,  # Show averages for comparison
        allow_negative=False  # Traditional absolute velocities
    )
    
    # Create plots for single session (3D trajectories)
    print("\nCreating 3D trajectory plots...")
    plot_rhand_trajectory_3d(
        data_paths_mm=data_path_mm,
        curated_paths=curated_path,
        end_var='max',
        save_dir=save_dir,
        bare=False,
        interactive=True,  # Enable interactive mode
        smooth=True  # Enable smoothing
    )
    
    # Uncomment below for additional functionality:
    
    # # Create single reach overlay plot for autotrainer data
    # row_indices = [8]  # Process rows (1-based)
    # plot_single_reach_overlay_autotrainer(
    #     vid_path=vid_path,
    #     curated_path=curated_path,
    #     row_ndx=row_indices,  # Pass list of row numbers (1-based)
    #     data_path_mm=data_path_mm,
    #     pixel_data_path=data_path_pixels,  # REQUIRED: for DLC data with hand categories
    #     save_path=save_dir,  # Save directory for multiple files
    #     export_type='png',  # 'png' or 'eps'
    #     tag='autotrainer'
    # )
    
    # # Create trajectory video
    # row_ndx_video = 3  # Create video for specific row
    # create_reach_trajectory_video(
    #     vid_path=vid_path,
    #     curated_path=curated_path,
    #     row_ndx=row_ndx_video,  # Single row number (1-based)
    #     data_path_mm=data_path_mm,
    #     pixel_data_path=data_path_pixels,
    #     save_path=os.path.join(save_dir, f'reach_video_trail_row{row_ndx_video}.mp4'),
    #     fps=10,
    #     style="trail",  # Hand overlay + trailing trajectory
    #     gamma=1.7,  # Brighten images
    #     sharpen=True,
    #     sharpen_method="gaussian"
    # )
    
    # Create reach end overlay for specific frame
    # target_frame = 1500  # Frame number to analyze (0-based indexing)
    # reach_end_overlay(
    #     vid_path=vid_path,
    #     data_path_mm=data_path_mm,
    #     pixel_data_path=data_path_pixels,
    #     curated_path=curated_path,
    #     frame_number=target_frame,
    #     save_path=os.path.join(save_dir, f'reach_end_overlay_frame{target_frame}'),
    #     export_type='png',
    #     gamma=1.2,
    #     sharpen=True,
    #     sharpen_method="gaussian"
    # )
    
    print(f"\nPlots saved to: {save_dir}")
    print("Analysis complete!")


if __name__ == "__main__":
    main()
    #     data_paths_mm=data_path_mm,
    #     curated_paths=curated_path,
    #     end_var='end',
    #     save_dir=save_dir,
    #     bare=False,  # Regular mode
    #     interactive=True,  # Enable interactive mode
    #     smooth=False  # No smoothing for comparison
    # )
    
    # plot_rhand_trajectory_2d_zx(
    #     data_paths_mm=data_path_mm,
    #     curated_paths=curated_path,
    #     end_var='max',
    #     save_dir=save_dir,
    #     bare=True,
    #     interactive=True,  # Enable interactive mode
    #     smooth=True  # Enable smoothing
    # )

    # Example: Multiple row processing (1-based indexing)

    vid_path = r"Z:\PHYS\ChristieLab\Data\ReachingData\CompressedData\20251023\christielab09\session002\20251023_christielab09_session002_left.mp4"  # Add actual video path when available
    pixel_data_path = r"Z:\PHYS\ChristieLab\Data\ReachingData\CompressedData\20251023\christielab09\session002\20251023_christielab09_session002_leftDLC_resnet50_JetNet1Nov18shuffle1_1030000.h5"  # Set to pixel data path if using DLC data with hand categories
    curated_path = r"C:\Users\reynoben\Documents\Curators\michelle-fixed-cam\20251023_christielab09_session002_michelle-fixed-cam.xlsx"
    # vid_path = r"Z:\PHYS\ChristieLab\Data\ReachingData\CompressedData\20251106\christielab09\session001\20251106_christielab09_session001_sideCam-0000.mp4"  # Add actual video path when available
    # pixel_data_path = r"Z:\PHYS\ChristieLab\Data\ReachingData\CompressedData\20251106\christielab09\session001\20251106_christielab09_session001_sideCam-0000DLC_resnet50_JetNet1Nov18shuffle1_1030000.h5"  # Set to pixel data path if using DLC data with hand categories
    # curated_path = r"C:\Users\reynoben\Documents\Curators\michelle-fixed-cam\20251106_christielab09_session001_michelle-fixed-cam.xlsx"
    # row_indices = [8]  # Process rows 10 (10th row in Excel)
    # plot_single_reach_overlay_autotrainer(
    #     vid_path=vid_path,
    #     curated_path=curated_path,
    #     row_ndx=row_indices,  # Pass list of row numbers (1-based)
    #     data_path_mm=data_path_mm,
    #     pixel_data_path=pixel_data_path,  # REQUIRED: for DLC data with hand categories
    #     save_path=save_dir,  # Save directory for multiple files
    #     export_type='eps',  # 'png' or 'eps'
    #     tag ='harmaline'
    # )
    
    # Example: Create trajectory video (1-based indexing)
    # row_ndx_video = 3  # Create video for row 10
    # create_reach_trajectory_video(
    #     vid_path=vid_path,
    #     curated_path=curated_path,
    #     row_ndx=row_ndx_video,  # Single row number (1-based)
    #     data_path_mm=data_path_mm,
    #     pixel_data_path=pixel_data_path,  # REQUIRED: for DLC data with hand categories
    #     save_path=os.path.join(save_dir, f'reach_video_trail_row{row_ndx_video}.mp4'),
    #     fps=10,  # Output video frame rate (default is now 10 fps)
    #     style="trail",  # Hand overlay + trailing trajectory
    #     gamma=1.7,  # Brighten images (>1.0 brightens, <1.0 darkens, 1.0=no change)
    #     sharpen=True,  # Apply sharpening filter for clearer images
    #     sharpen_method="gaussian"  # Use Gaussian unsharp mask ("kernel" or "gaussian")
    # )
    
    # plot_rhand_trajectory_2d_zx(
    #     data_paths_mm=data_path_mm,
    #     curated_paths=curated_path,
    #     end_var='end',
    #     save_dir=save_dir,
    #     bare=False,  # Regular mode
    #     interactive=True,  # Enable interactive mode
    #     smooth=False  # No smoothing for comparison
    # )
    
    # Example: Create reach end overlay for specific frame
    # target_frame = 1500  # Frame number to analyze (0-based indexing)
    # reach_end_overlay(
    #     vid_path=vid_path,
    #     data_path_mm=data_path_mm,
    #     pixel_data_path=pixel_data_path,
    #     curated_path=curated_path,
    #     frame_number=target_frame,
    #     save_path=os.path.join(save_dir, f'reach_end_overlay_frame{target_frame}'),  # Extension added automatically
    #     export_type='eps',  # 'png', 'eps', 'svg', 'pdf', etc.
    #     gamma=1.2,  # Brighten image
    #     sharpen=True,  # Apply sharpening
    #     sharpen_method="gaussian"  # Use Gaussian unsharp mask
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
    

def reach_end_overlay(vid_path, data_path_mm, pixel_data_path, curated_path, frame_number, save_path, export_type='png', gamma=1.0, sharpen=False, sharpen_method="kernel"):
    """
    Create an overlay figure showing a specific frame with hand trajectory from reach init to that frame,
    plus pellet location overlay.
    
    Args:
        vid_path: Path to video file
        data_path_mm: Path to H5 file with 3D mm data (autotrainer format)
        pixel_data_path: Path to pixel data file (for DLC data with hand categories) - REQUIRED
        curated_path: Path to curator Excel file
        frame_number: Specific frame number to display (0-based indexing)
        save_path: Path to save the output figure
        export_type: File format for exported figure ('png', 'eps', 'svg', etc.)
        gamma: Gamma correction factor (default=1.0, >1.0 brightens, <1.0 darkens)
        sharpen: Whether to apply sharpening filter to improve image clarity (default=False)
        sharpen_method: Sharpening method - "kernel" (convolution) or "gaussian" (unsharp mask)
    
    Returns:
        None (saves figure to save_path)
    """
    # Load curator data
    curated_data = pd.read_excel(curated_path)
    
    # Find the closest reach that contains this frame
    best_row = None
    min_distance = float('inf')
    
    for idx, row in curated_data.iterrows():
        reach_init = int(row['reachInit'])
        reach_end = int(row['reachEnd'])
        
        # Check if frame is within this reach
        if reach_init <= frame_number <= reach_end:
            # Frame is within reach - this is ideal
            best_row = row
            break
        else:
            # Calculate distance to this reach
            distance = min(abs(frame_number - reach_init), abs(frame_number - reach_end))
            if distance < min_distance:
                min_distance = distance
                best_row = row
    
    if best_row is None:
        print(f"Error: No curator data available")
        return
    
    reach_init = int(best_row['reachInit'])
    reach_end = int(best_row['reachEnd'])
    
    print(f"Using reach from frame {reach_init} to {reach_end} for target frame {frame_number}")
    
    # Load hand trajectory data
    print("Loading hand trajectory data...")
    
    # Load pixel data (DLC format)
    pixel_data = pd.read_hdf(pixel_data_path)
    print(f"Pixel data shape: {pixel_data.shape}")
    print(f"Pixel data columns: {pixel_data.columns.names}")
    
    # Handle DLC MultiIndex structure
    if isinstance(pixel_data.columns, pd.MultiIndex):
        if len(pixel_data.columns.names) == 3:  # (scorer, bodypart, coordinate)
            print("Detected 3-level MultiIndex (scorer, bodypart, coordinate)")
            scorer = pixel_data.columns.get_level_values(0)[0]
            
            # Find right hand categories using likelihood
            bodyparts = pixel_data.columns.get_level_values(1).unique()
            right_hand_parts = [bp for bp in bodyparts if 'right' in bp.lower() and 'hand' in bp.lower()]
            
            if not right_hand_parts:
                print("Warning: No right hand bodyparts found, using first available bodypart")
                right_hand_parts = [bodyparts[0]]
            
            print(f"Found right hand bodyparts: {right_hand_parts}")
            
            # Get coordinates for each right hand part and select based on likelihood
            x_coords = []
            y_coords = []
            likelihoods = []
            
            for part in right_hand_parts:
                x = pixel_data[(scorer, part, 'x')].values
                y = pixel_data[(scorer, part, 'y')].values
                likelihood = pixel_data[(scorer, part, 'likelihood')].values
                
                x_coords.append(x)
                y_coords.append(y)
                likelihoods.append(likelihood)
            
            # Stack arrays for processing
            x_stack = np.stack(x_coords, axis=1)  # (frames, bodyparts)
            y_stack = np.stack(y_coords, axis=1)
            likelihood_stack = np.stack(likelihoods, axis=1)
            
            # Select highest likelihood point for each frame
            best_indices = np.argmax(likelihood_stack, axis=1)
            x2keep = x_stack[np.arange(len(x_stack)), best_indices]
            y2keep = y_stack[np.arange(len(y_stack)), best_indices]
            
        else:
            print("Unexpected MultiIndex structure")
            return
    else:
        print("Single-level columns detected")
        return
    
    # Load pellet location data from 3D mm data
    print("Loading pellet location data...")
    mm_data = pd.read_hdf(data_path_mm)
    
    # Find pellet coordinates at the target frame
    if frame_number < len(mm_data):
        # Assuming pellet coordinates are in the mm_data
        # You may need to adjust these column names based on your data structure
        if 'pellet_x' in mm_data.columns:
            pellet_x_mm = mm_data.loc[frame_number, 'pellet_x']
            pellet_y_mm = mm_data.loc[frame_number, 'pellet_y']
            pellet_z_mm = mm_data.loc[frame_number, 'pellet_z']
        else:
            # Try to find pellet-related columns
            pellet_cols = [col for col in mm_data.columns if 'pellet' in col.lower()]
            if pellet_cols:
                print(f"Available pellet columns: {pellet_cols}")
                # Use first three pellet columns as x, y, z
                pellet_x_mm = mm_data.loc[frame_number, pellet_cols[0]]
                pellet_y_mm = mm_data.loc[frame_number, pellet_cols[1]]
                pellet_z_mm = mm_data.loc[frame_number, pellet_cols[2]] if len(pellet_cols) > 2 else 0
            else:
                print("Warning: No pellet coordinates found in mm data")
                pellet_x_mm = pellet_y_mm = pellet_z_mm = 0
    else:
        print(f"Warning: Frame {frame_number} exceeds data length")
        pellet_x_mm = pellet_y_mm = pellet_z_mm = 0
    
    # TODO: Convert pellet mm coordinates to pixel coordinates
    # This requires calibration data that maps 3D mm to 2D pixels
    # For now, we'll use placeholder coordinates
    pellet_x_pixel = 100  # Placeholder
    pellet_y_pixel = 100  # Placeholder
    
    print(f"Pellet location: ({pellet_x_mm:.2f}, {pellet_y_mm:.2f}, {pellet_z_mm:.2f}) mm -> ({pellet_x_pixel}, {pellet_y_pixel}) pixels")
    
    # Create the overlay figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    # Open video and get the target frame
    cap = cv2.VideoCapture(vid_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {vid_path}")
        return
    
    # Get target frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ret, frame = cap.read()
    
    if not ret:
        print(f"Error: Could not read frame {frame_number}")
        cap.release()
        return
    
    # Apply image processing
    frame = process_frame(frame, gamma=gamma, sharpen=sharpen, sharpen_method=sharpen_method)
    
    # Convert frame to RGB and display
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    ax.imshow(frame_rgb)
    
    # Plot hand trajectory from reach_init to current frame
    if frame_number >= reach_init:
        traj_start = max(reach_init, 0)
        traj_end = min(frame_number, len(x2keep) - 1)
        
        if traj_end > traj_start:
            traj_x = x2keep[traj_start:traj_end+1]
            traj_y = y2keep[traj_start:traj_end+1]
            
            # Remove NaN values
            valid_mask = ~(np.isnan(traj_x) | np.isnan(traj_y))
            traj_x_clean = traj_x[valid_mask]
            traj_y_clean = traj_y[valid_mask]
            
            if len(traj_x_clean) > 3:
                # Apply smoothing to trajectory
                traj_x_smooth = smooth_trajectory_savgol(traj_x_clean)
                traj_y_smooth = smooth_trajectory_savgol(traj_y_clean)
                
                # Plot trajectory
                ax.plot(traj_x_smooth, traj_y_smooth, color='orange', linewidth=3, alpha=0.8, label='Hand Trajectory')
            else:
                ax.plot(traj_x_clean, traj_y_clean, color='orange', linewidth=3, alpha=0.8, label='Hand Trajectory')
    
    # Plot current hand position
    if not (np.isnan(x2keep[frame_number]) or np.isnan(y2keep[frame_number])):
        ax.scatter(x2keep[frame_number], y2keep[frame_number], 
                  color='red', s=150, edgecolors='black', linewidth=2, 
                  zorder=5, label='Current Hand Position')
    
    # Plot reach init position
    if not (np.isnan(x2keep[reach_init]) or np.isnan(y2keep[reach_init])):
        ax.scatter(x2keep[reach_init], y2keep[reach_init], 
                  color='green', s=150, edgecolors='black', linewidth=2, 
                  zorder=5, label='Reach Init')
    
    # Plot pellet location
    ax.scatter(pellet_x_pixel, pellet_y_pixel, 
              color='yellow', s=200, edgecolors='black', linewidth=2,
              marker='*', zorder=6, label='Pellet')
    
    # Add title and labels
    ax.set_title(f'Reach Trajectory Overlay - Frame {frame_number}\n'
                f'Trajectory from Frame {reach_init} to {frame_number}', fontsize=14)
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


if __name__ == "__main__":
    main()