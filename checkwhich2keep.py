import os
import numpy as np
import pandas as pd

def find_highest_z_reach(data_path, curated_path):
    """Find the reach with the highest initial z value and return its init index."""
    # Load data
    data = pd.read_hdf(data_path)
    curated_data = pd.read_excel(curated_path)
    
    # Check if it's a DLC file
    is_dlc = 'DLC' in data_path
    scorer = data.columns.levels[0][0] if is_dlc else None
    
    max_z_value = float('-inf')
    max_z_init_index = None
    max_z_row_index = None
    
    # Loop through all reaches in the curated data
    for i, row in curated_data.iterrows():
        if row['behaviors'] not in ['grabbed', 'dropped']:
            continue
        
        init_idx = row['reachInit']
        
        # Get the z value at the init point
        if is_dlc:
            # For DLC format
            z_value = data[scorer]['Hand']['z'].values[init_idx]
        else:
            # For regular format
            z_value = data['Hand']['z_filt'].values[init_idx]
        
        # Check if this z value is the highest so far
        if z_value > max_z_value:
            max_z_value = z_value
            max_z_init_index = init_idx
            max_z_row_index = i
    
    return {
        'init_index': max_z_init_index,
        'row_index': max_z_row_index,
        'z_value': max_z_value
    }

def main():
    # Use the last file path from the original script (most recent data)
    data_path_mm = r"Z:\PHYS\ChristieLab\Data\MSP_Z\Reach_Training\2024\20241021\christie2P\session003\20241021_christie2P_session003_filt_data.h5"
    curated_path = r"C:\Users\reynoben\Documents\Curators\ChristieGrantFigures\20241021_christie2P_session003_ChristieGrantFigures.xlsx"
    
    result = find_highest_z_reach(data_path_mm, curated_path)
    
    print(f"Reach with highest initial z value:")
    print(f"  Init index: {result['init_index']}")
    print(f"  Row index in curated data: {result['row_index']}")
    print(f"  Z value: {result['z_value']:.2f}")

if __name__ == "__main__":
    main()