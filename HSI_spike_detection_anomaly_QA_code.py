
#!/usr/bin/env python3
"""
NEON Hyperspectral Anomalous Pixel Detector
Command-line tool for detecting anomalous spikes in NEON L1 HDF5 hyperspectral imagery

Usage:
    python neon_hsi_anomaly_detector.py input.h5 -o output_mask.tif
    python neon_hsi_anomaly_detector.py input.h5 --spike-multiplier 10 --min-spike-height 800 --min-neighbor-avg 600
"""

import argparse
import sys
import h5py
import numpy as np
from pathlib import Path
import json
from datetime import datetime
try:
    from rasterio.crs import CRS
    from rasterio.transform import Affine
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False


def load_neon_hsi_data(hdf5_path, reflectance_dataset='Reflectance/Reflectance_Data'):
    """
    Load hyperspectral reflectance data from NEON L1 HDF5 file.
    
    Args:
        hdf5_path: Path to HDF5 file
        reflectance_dataset: Path to reflectance data within HDF5 structure
        
    Returns:
        data: 3D numpy array (bands, rows, cols)
        metadata: Dictionary with metadata (including CRS and transform)
    """
    print(f"Loading HDF5 file: {hdf5_path}")
    
    with h5py.File(hdf5_path, 'r') as f:
        # Try to find the reflectance data
        data_path = None
        
        if reflectance_dataset in f:
            data_path = reflectance_dataset
        else:
            # NEON L1 files have site code as root group - auto-detect
            print(f"Dataset '{reflectance_dataset}' not found.")
            print(f"Available root groups: {list(f.keys())}")
            
            # Try to find reflectance data under site code
            for key in f.keys():
                # Try common NEON L1 patterns
                candidates = [
                    f"{key}/Reflectance/Reflectance_Data",
                    f"{key}/Reflectance_Data",
                    f"{key}_Reflectance_Reflectance_Data"
                ]
                
                for candidate in candidates:
                    if candidate in f:
                        data_path = candidate
                        print(f"Auto-detected reflectance data at: {data_path}")
                        break
                
                if data_path:
                    break
        
        if data_path is None:
            raise ValueError(f"Could not find reflectance data. Check HDF5 structure with HDFView or h5dump.")
        
        # Extract site code from path
        site_code = data_path.split('/')[0]
        
        # Load reflectance data - NEON format is (lines, samples, bands)
        data = f[data_path][:]
        print(f"Original data shape: {data.shape} (lines, samples, bands)")
        
        # Transpose to (bands, lines, samples)
        data = np.transpose(data, (2, 0, 1))
        
        # Apply spatial transformation to match correct orientation
        # Flip horizontally to correct mirror image
        data = np.flip(data, axis=2)
        print(f"Transformed shape: {data.shape} (bands, rows, cols)")
        
        # Load metadata if available
        metadata = {'site_code': site_code}
        
        # Try multiple metadata path patterns
        meta_paths = [
            f'{site_code}/Reflectance/Metadata',
            'Reflectance/Metadata'
        ]
        
        for meta_path in meta_paths:
            if meta_path in f:
                meta_group = f[meta_path]
                for key in meta_group.keys():
                    try:
                        metadata[key] = meta_group[key][()]
                    except:
                        pass
                break
        
        # Try to get wavelength information
        wavelength_paths = [
            f'{site_code}/Reflectance/Metadata/Spectral_Data/Wavelength',
            'Reflectance/Metadata/Spectral_Data/Wavelength'
        ]
        
        for wl_path in wavelength_paths:
            if wl_path in f:
                metadata['wavelengths'] = f[wl_path][:]
                break
        
        # Extract spatial metadata for georeferencing
        crs = None
        transform = None
        
        if HAS_RASTERIO:
            # Try to find coordinate system information
            coord_paths = [
                f'{site_code}/Reflectance/Metadata/Coordinate_System',
                f'{site_code}/Coordinate_System'
            ]
            
            for coord_path in coord_paths:
                if coord_path in f:
                    coord_group = f[coord_path]
                    
                    # Get EPSG code
                    if 'EPSG Code' in coord_group:
                        epsg_code = coord_group['EPSG Code'][()]
                        if isinstance(epsg_code, bytes):
                            epsg_code = epsg_code.decode('utf-8')
                        try:
                            if isinstance(epsg_code, (int, np.integer)):
                                crs = CRS.from_epsg(int(epsg_code))
                            elif isinstance(epsg_code, str):
                                epsg_num = ''.join(filter(str.isdigit, epsg_code))
                                if epsg_num:
                                    crs = CRS.from_epsg(int(epsg_num))
                        except:
                            pass
                    
                    # Get Map_Info for geotransform
                    if 'Map_Info' in coord_group:
                        map_info = coord_group['Map_Info'][()]
                        if isinstance(map_info, bytes):
                            map_info = map_info.decode('utf-8')
                        try:
                            parts = map_info.strip('{}').split(',')
                            if len(parts) >= 7:
                                ref_x = float(parts[1].strip())
                                ref_y = float(parts[2].strip())
                                map_x = float(parts[3].strip())
                                map_y = float(parts[4].strip())
                                pixel_size_x = float(parts[5].strip())
                                pixel_size_y = float(parts[6].strip())
                                
                                ul_x = map_x - (ref_x - 1) * pixel_size_x
                                ul_y = map_y + (ref_y - 1) * pixel_size_y
                                
                                transform = Affine(pixel_size_x, 0, ul_x,
                                                 0, -pixel_size_y, ul_y)
                        except:
                            pass
                    
                    if crs or transform:
                        break
        
        metadata['crs'] = crs
        metadata['transform'] = transform
        
        # Get data scale factor and offset if available
        scale_factor = 1.0
        data_ignore_value = -9999
        
        for path in [f'{site_code}/Reflectance/Metadata/Spectral_Data',
                     'Reflectance/Metadata/Spectral_Data']:
            if path in f:
                spec_group = f[path]
                if 'Data_Ignore_Value' in spec_group:
                    data_ignore_value = spec_group['Data_Ignore_Value'][()]
                if 'Scale_Factor' in spec_group:
                    scale_factor = spec_group['Scale_Factor'][()]
                break
        
        metadata['scale_factor'] = scale_factor
        metadata['data_ignore_value'] = data_ignore_value
        
        print(f"Data shape: {data.shape}")
        print(f"Data type: {data.dtype}")
        print(f"Data value range: {np.min(data)} to {np.max(data)}")
        print(f"Scale factor: {scale_factor}")
        print(f"Data ignore value: {data_ignore_value}")
        
        # Show sample of non-ignore values
        valid_data = data[data != data_ignore_value]
        if len(valid_data) > 0:
            print(f"Valid data range: {np.min(valid_data)} to {np.max(valid_data)}")
            print(f"Valid data mean: {np.mean(valid_data):.2f}")
    
    return data, metadata


def detect_spike_anomalies(data, spike_multiplier=10, min_spike_height=1000, 
                          start_band=5, end_exclude=40, nodata_value=-100,
                          scale_factor=1.0, data_ignore_value=-9999, min_neighbor_avg=700,
                          wavelengths=None):
    """
    Detect anomalous pixels with spike artifacts in hyperspectral data.
    
    A pixel is flagged as anomalous if ANY band shows a spike that:
    1. Exceeds min_spike_height in absolute value
    2. Is spike_multiplier times greater than the average of neighboring bands
    3. The center and neighboring bands are all valid (not nodata)
    
    Args:
        data: 3D numpy array (bands, rows, cols)
        spike_multiplier: Spike must be this many times > local mean
        min_spike_height: Minimum absolute value for spike detection
        start_band: Skip first N bands (noisy blue end)
        end_exclude: Skip last N bands (noisy SWIR end)
        nodata_value: Value indicating invalid/nodata pixels (water absorption = -100)
        scale_factor: Scale factor from metadata to convert to reflectance
        data_ignore_value: Data ignore value from metadata
        min_neighbor_avg: Minimum neighbor average to avoid false positives in low-signal regions
        wavelengths: Array of wavelengths (nm) corresponding to each band
        
    Returns:
        anomaly_mask: 2D boolean array (rows, cols) - True for anomalous pixels
        spike_counts: 2D array counting number of spike bands per pixel
    """
    num_bands, rows, cols = data.shape
    print(f"\nDetecting anomalies...")
    print(f"  Total bands: {num_bands}")
    print(f"  Analyzing bands: {start_band} to {num_bands - end_exclude}")
    print(f"  Spike multiplier: {spike_multiplier}")
    print(f"  Min spike height: {min_spike_height}")
    print(f"  NoData value (water absorption): {nodata_value}")
    print(f"  Data ignore value: {data_ignore_value}")
    
    # Select bands to analyze (exclude noisy ends)
    end_band = num_bands - end_exclude
    data_subset = data[start_band:end_band, :, :]
    num_analyze_bands = end_band - start_band
    
    # Create mask for water absorption bands to exclude from spike detection
    water_absorption_mask = np.zeros(num_analyze_bands, dtype=bool)
    if wavelengths is not None and len(wavelengths) >= end_band:
        wavelengths_subset = wavelengths[start_band:end_band]
        # Water absorption bands: 1340-1445 nm and 1790-1955 nm
        water_absorption_mask = (
            ((wavelengths_subset >= 1340) & (wavelengths_subset <= 1445)) |
            ((wavelengths_subset >= 1790) & (wavelengths_subset <= 1955))
        )
        num_excluded = np.sum(water_absorption_mask)
        print(f"  Excluding {num_excluded} water absorption bands (1340-1445 nm, 1790-1955 nm)")
    else:
        print(f"  Warning: No wavelength information available - cannot exclude water absorption bands")
    
    # Diagnostic: Check how many pixels exceed threshold in general
    valid_pixels = (data_subset != nodata_value) & (data_subset != data_ignore_value)
    high_pixels = (data_subset > min_spike_height) & valid_pixels
    pct_high = (np.sum(high_pixels) / np.sum(valid_pixels) * 100) if np.sum(valid_pixels) > 0 else 0
    print(f"  Diagnostic: {pct_high:.2f}% of all valid measurements exceed {min_spike_height}")
    
    # Initialize spike detection arrays
    spike_counts = np.zeros((rows, cols), dtype=np.int32)
    
    # Check each band for spikes relative to neighbors
    for i in range(1, num_analyze_bands - 1):
        # Skip water absorption bands
        if water_absorption_mask[i]:
            continue
        
        if (i + 1) % 50 == 0:
            print(f"  Processing band {i+1}/{num_analyze_bands-2}...")
        
        left_band = data_subset[i-1, :, :]
        center_band = data_subset[i, :, :]
        right_band = data_subset[i+1, :, :]
        
        # Validity checks (exclude water absorption bands = -100 AND data ignore values = -9999)
        valid_center = (center_band != nodata_value) & (center_band != data_ignore_value)
        valid_left = (left_band != nodata_value) & (left_band != data_ignore_value)
        valid_right = (right_band != nodata_value) & (right_band != data_ignore_value)
        all_valid = valid_center & valid_left & valid_right
        
        # Calculate average of neighbors
        with np.errstate(divide='ignore', invalid='ignore'):
            neighbor_avg = (left_band + right_band) / 2.0
        
        # Spike criteria - with minimum neighbor threshold to avoid false positives
        # If neighbors are too low (near atmospheric absorption or noise), skip comparison
        # Balance between catching real spikes and avoiding false positives in low-signal regions
        neighbors_valid = neighbor_avg >= min_neighbor_avg
        
        is_spike = (
            (center_band > min_spike_height) &
            (center_band > neighbor_avg * spike_multiplier) &
            all_valid &
            neighbors_valid
        )
        
        # Debug multiple bands
        if i in [1, 50, 100, 200, 300]:
            n_exceeds_height = np.sum((center_band > min_spike_height) & all_valid)
            n_exceeds_mult = np.sum((center_band > neighbor_avg * spike_multiplier) & all_valid)
            n_both = np.sum(is_spike)
            print(f"  Debug band {i}: {n_exceeds_height} exceed height, {n_exceeds_mult} exceed multiplier, {n_both} meet both")
            if n_both > 0:
                spike_vals = center_band[is_spike]
                neighbor_vals = neighbor_avg[is_spike]
                ratios = center_band[is_spike] / neighbor_avg[is_spike]
                print(f"    Sample spikes: vals={spike_vals[:3]}, neighbors={neighbor_vals[:3]}, ratios={ratios[:3]}")
        
        # Accumulate spike counts
        spike_counts += is_spike.astype(np.int32)
    
    # Pixel is anomalous if ANY band has a spike
    anomaly_mask = spike_counts > 0
    
    num_anomalous = np.sum(anomaly_mask)
    # Count valid pixels (exclude both nodata types)
    valid_mask = (data[0, :, :] != nodata_value) & (data[0, :, :] != data_ignore_value)
    total_valid = np.sum(valid_mask)
    pct_anomalous = (num_anomalous / total_valid * 100) if total_valid > 0 else 0
    
    print(f"\n  Results:")
    print(f"    Total valid pixels: {total_valid:,}")
    print(f"    Anomalous pixels: {num_anomalous:,}")
    print(f"    Percentage anomalous: {pct_anomalous:.2f}%")
    print(f"    Max spikes in single pixel: {np.max(spike_counts)}")
    
    return anomaly_mask, spike_counts


def save_results(anomaly_mask, spike_counts, output_path, stats_path=None, 
                input_file=None, metadata=None, params=None):
    """
    Save anomaly detection results.
    
    Args:
        anomaly_mask: 2D boolean array
        spike_counts: 2D array with spike counts per pixel
        output_path: Path for output mask file
        stats_path: Optional path for statistics JSON file
        input_file: Original input filename for metadata
        metadata: Dictionary with original image metadata
        params: Dictionary with detection parameters
    """
    try:
        import rasterio
        from rasterio.transform import from_origin
        has_rasterio = True
    except ImportError:
        has_rasterio = False
        print("\nWarning: rasterio not installed. Saving as numpy array instead of GeoTIFF.")
    
    output_path = Path(output_path)
    
    if has_rasterio and output_path.suffix.lower() in ['.tif', '.tiff']:
        # Save as GeoTIFF
        print(f"\nSaving anomaly mask to: {output_path}")
        
        # Use spatial metadata if available
        crs = metadata.get('crs') if metadata else None
        transform = metadata.get('transform') if metadata else None
        
        if transform is None:
            from rasterio.transform import from_origin
            transform = from_origin(0, 0, 1, 1)
            print("Warning: No geotransform found. Using identity matrix.")
        
        if crs:
            print(f"Using CRS: {crs}")
        
        with rasterio.open(
            output_path,
            'w',
            driver='GTiff',
            height=anomaly_mask.shape[0],
            width=anomaly_mask.shape[1],
            count=2,  # Two bands: mask and spike counts
            dtype=rasterio.uint8,
            crs=crs,
            transform=transform,
            compress='lzw'
        ) as dst:
            dst.write(anomaly_mask.astype(np.uint8), 1)
            dst.write(np.clip(spike_counts, 0, 255).astype(np.uint8), 2)
            dst.set_band_description(1, 'Anomaly_Mask')
            dst.set_band_description(2, 'Spike_Counts')
    else:
        # Save as numpy array
        np_output = output_path.with_suffix('.npz')
        print(f"\nSaving anomaly data to: {np_output}")
        np.savez_compressed(
            np_output,
            anomaly_mask=anomaly_mask,
            spike_counts=spike_counts
        )
    
    # Save statistics
    if stats_path or params:
        if stats_path is None:
            stats_path = output_path.with_suffix('.json')
        
        stats = {
            'input_file': str(input_file) if input_file else None,
            'processing_date': datetime.now().isoformat(),
            'parameters': params or {},
            'results': {
                'total_pixels': int(anomaly_mask.size),
                'valid_pixels': int(np.sum(~np.isnan(anomaly_mask))),
                'anomalous_pixels': int(np.sum(anomaly_mask)),
                'percentage_anomalous': float(np.sum(anomaly_mask) / anomaly_mask.size * 100),
                'max_spike_count': int(np.max(spike_counts)),
                'mean_spike_count': float(np.mean(spike_counts[anomaly_mask])) if np.any(anomaly_mask) else 0
            }
        }
        
        if metadata:
            stats['metadata'] = {k: str(v) for k, v in metadata.items() if k != 'wavelengths'}
        
        print(f"Saving statistics to: {stats_path}")
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description='Detect anomalous pixels in NEON L1 HDF5 hyperspectral imagery',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with default parameters
  python neon_hsi_anomaly_detector.py flight_line.h5 -o anomaly_mask.tif
  
  # Adjust sensitivity
  python neon_hsi_anomaly_detector.py flight_line.h5 -o mask.tif --spike-multiplier 15
  
  # Process with custom band range
  python neon_hsi_anomaly_detector.py flight_line.h5 -o mask.tif --start-band 10 --end-exclude 30
  
  # Save statistics separately
  python neon_hsi_anomaly_detector.py flight_line.h5 -o mask.tif --stats stats.json
        """
    )
    
    parser.add_argument('input', type=str, help='Input NEON L1 HDF5 file')
    parser.add_argument('-o', '--output', type=str, required=True,
                       help='Output path for anomaly mask (.tif or .npz)')
    parser.add_argument('--dataset', type=str, default='Reflectance/Reflectance_Data',
                       help='HDF5 dataset path for reflectance data (default: Reflectance/Reflectance_Data)')
    parser.add_argument('--spike-multiplier', type=float, default=10.0,
                       help='Spike must be this many times greater than local mean (default: 10)')
    parser.add_argument('--min-spike-height', type=float, default=1000.0,
                       help='Minimum absolute value for spike detection (default: 1000)')
    parser.add_argument('--start-band', type=int, default=5,
                       help='Skip first N bands (noisy blue end) (default: 5)')
    parser.add_argument('--end-exclude', type=int, default=40,
                       help='Skip last N bands (noisy SWIR end) (default: 40)')
    parser.add_argument('--nodata', type=float, default=-100.0,
                       help='NoData value in reflectance data (default: -100)')
    parser.add_argument('--min-neighbor-avg', type=float, default=700.0,
                       help='Minimum neighbor average to avoid false positives (default: 700)')
    parser.add_argument('--stats', type=str, default=None,
                       help='Optional path for statistics JSON output')
    
    args = parser.parse_args()
    
    # Validate input
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)
    
    print("="*60)
    print("NEON Hyperspectral Anomalous Pixel Detector")
    print("="*60)
    
    try:
        # Load data
        data, metadata = load_neon_hsi_data(input_path, args.dataset)
        
        # Detect anomalies
        anomaly_mask, spike_counts = detect_spike_anomalies(
            data,
            spike_multiplier=args.spike_multiplier,
            min_spike_height=args.min_spike_height,
            start_band=args.start_band,
            end_exclude=args.end_exclude,
            nodata_value=args.nodata,
            scale_factor=metadata.get('scale_factor', 1.0),
            data_ignore_value=metadata.get('data_ignore_value', -9999),
            min_neighbor_avg=args.min_neighbor_avg,
            wavelengths=metadata.get('wavelengths')
        )
        
        # Save results
        params = {
            'spike_multiplier': args.spike_multiplier,
            'min_spike_height': args.min_spike_height,
            'start_band': args.start_band,
            'end_exclude': args.end_exclude,
            'nodata_value': args.nodata,
            'dataset_path': args.dataset
        }
        
        save_results(
            anomaly_mask, 
            spike_counts, 
            args.output,
            stats_path=args.stats,
            input_file=input_path,
            metadata=metadata,
            params=params
        )
        
        print("\n" + "="*60)
        print("Processing complete!")
        print("="*60)
        
    except Exception as e:
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
