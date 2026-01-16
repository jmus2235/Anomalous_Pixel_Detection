import h5py
import numpy as np

# Load and check actual data values
# Use raw string (r prefix) or forward slashes for Windows paths
with h5py.File(r'C:\Users\jmusinsky\Documents\Python Scripts\Anomalous_Pixel_Detection\data\2022_FullSite_D16_2022_ABBY_5_L1_Spectrometer_BidirectionalReflectanceH5_2022071115_NEON_D16_ABBY_DP1_L024-1_20220711_bidirectional_reflectance.h5', 'r') as f:
    # First, let's see what's in the file
    print("Root groups:", list(f.keys()))
    
    # Adjust this path based on what you see above
    # It should be something like 'ABBY/Reflectance/Reflectance_Data'
    data = f['ABBY/Reflectance/Reflectance_Data'][:]  # Replace ABBY with your site code
    
    # Transpose to match processing
    data = np.transpose(data, (2, 0, 1))
    data = np.flip(data, axis=2)
    
    # Select middle bands (like your detection does)
    middle_band = data[100, :, :]  # Band 100 as example
    
    # Exclude nodata
    valid = (middle_band != -100) & (middle_band != -9999)
    valid_vals = middle_band[valid]
    
    print(f"\nBand 100 statistics:")
    print(f"  Min: {np.min(valid_vals)}")
    print(f"  Max: {np.max(valid_vals)}")
    print(f"  Mean: {np.mean(valid_vals):.2f}")
    print(f"  Median: {np.median(valid_vals):.2f}")
    print(f"  Std: {np.std(valid_vals):.2f}")
    print(f"  % above 1000: {np.sum(valid_vals > 1000) / len(valid_vals) * 100:.2f}%")
    print(f"  % above 1500: {np.sum(valid_vals > 1500) / len(valid_vals) * 100:.2f}%")
    print(f"  95th percentile: {np.percentile(valid_vals, 95):.2f}")