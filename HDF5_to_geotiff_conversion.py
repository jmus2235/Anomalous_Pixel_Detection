
#!/usr/bin/env python3
"""
NEON HDF5 to GeoTIFF Converter
Converts NEON L1 HDF5 hyperspectral data to georeferenced GeoTIFF format

Usage:
    python neon_hdf5_to_geotiff.py input.h5 -o output.tif
    python neon_hdf5_to_geotiff.py input.h5 -o output.tif --bands 52 34 18
"""

import argparse
import sys
import h5py
import numpy as np
from pathlib import Path
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine


def extract_spatial_metadata(f, site_code):
    """
    Extract spatial reference and geotransform from NEON HDF5 file.
    
    Args:
        f: Open h5py File object
        site_code: NEON site code (e.g., 'ABBY')
        
    Returns:
        crs: rasterio CRS object
        transform: Affine transform
        metadata: Dictionary with additional metadata
    """
    metadata = {}
    
    # Try to find coordinate system information
    coord_paths = [
        f'{site_code}/Reflectance/Metadata/Coordinate_System',
        f'{site_code}/Coordinate_System',
        'Coordinate_System'
    ]
    
    coord_sys_string = None
    map_info = None
    epsg_code = None
    
    for coord_path in coord_paths:
        if coord_path in f:
            coord_group = f[coord_path]
            
            # Try to get coordinate system string (WKT or Proj4)
            if 'Coordinate_System_String' in coord_group:
                coord_sys_string = coord_group['Coordinate_System_String'][()]
                if isinstance(coord_sys_string, bytes):
                    coord_sys_string = coord_sys_string.decode('utf-8')
                metadata['coordinate_system_string'] = coord_sys_string
            
            # Try to get EPSG code
            if 'EPSG Code' in coord_group:
                epsg_code = coord_group['EPSG Code'][()]
                if isinstance(epsg_code, bytes):
                    epsg_code = epsg_code.decode('utf-8')
                metadata['epsg_code'] = epsg_code
            
            # Try to get Map_Info (ENVI-style header)
            if 'Map_Info' in coord_group:
                map_info = coord_group['Map_Info'][()]
                if isinstance(map_info, bytes):
                    map_info = map_info.decode('utf-8')
                metadata['map_info'] = map_info
            
            if coord_sys_string or map_info or epsg_code:
                break
    
    # Parse CRS
    crs = None
    if epsg_code:
        try:
            # Handle EPSG codes
            if isinstance(epsg_code, (int, np.integer)):
                crs = CRS.from_epsg(int(epsg_code))
            elif isinstance(epsg_code, str):
                # Try to extract number from string like "EPSG:32610"
                epsg_num = ''.join(filter(str.isdigit, epsg_code))
                if epsg_num:
                    crs = CRS.from_epsg(int(epsg_num))
            print(f"Using EPSG:{epsg_code} coordinate system")
        except Exception as e:
            print(f"Warning: Could not parse EPSG code: {e}")
    
    if crs is None and coord_sys_string:
        try:
            crs = CRS.from_string(coord_sys_string)
            print(f"Using coordinate system from WKT/Proj4 string")
        except Exception as e:
            print(f"Warning: Could not parse coordinate system string: {e}")
    
    # Parse Map_Info for geotransform
    transform = None
    if map_info:
        try:
            # ENVI Map_Info format: {Projection, ref_x, ref_y, map_x, map_y, pixel_size_x, pixel_size_y, ...}
            parts = map_info.strip('{}').split(',')
            if len(parts) >= 7:
                ref_x = float(parts[1].strip())
                ref_y = float(parts[2].strip())
                map_x = float(parts[3].strip())
                map_y = float(parts[4].strip())
                pixel_size_x = float(parts[5].strip())
                pixel_size_y = float(parts[6].strip())
                
                # Calculate upper-left corner
                # ref_x and ref_y are typically 1,1 (pixel coordinates)
                # map_x and map_y are the map coordinates of that pixel
                ul_x = map_x - (ref_x - 1) * pixel_size_x
                ul_y = map_y + (ref_y - 1) * pixel_size_y
                
                transform = Affine(pixel_size_x, 0, ul_x,
                                 0, -pixel_size_y, ul_y)
                print(f"Geotransform extracted from Map_Info")
                print(f"  Upper-left: ({ul_x:.2f}, {ul_y:.2f})")
                print(f"  Pixel size: {pixel_size_x:.2f} x {pixel_size_y:.2f} m")
        except Exception as e:
            print(f"Warning: Could not parse Map_Info: {e}")
    
    # Fallback to identity transform if nothing found
    if transform is None:
        print("Warning: No geotransform found. Using identity matrix.")
        transform = Affine(1, 0, 0, 0, -1, 0)
    
    if crs is None:
        print("Warning: No CRS found. Output will not be georeferenced.")
    
    return crs, transform, metadata


def load_reflectance_data(hdf5_path, band_indices=None):
    """
    Load reflectance data from NEON L1 HDF5 file.
    
    Args:
        hdf5_path: Path to HDF5 file
        band_indices: Optional list of band indices to extract (0-based)
        
    Returns:
        data: 3D numpy array (bands, rows, cols)
        wavelengths: Array of wavelengths (nm)
        crs: Coordinate reference system
        transform: Affine transform
        metadata: Dictionary with metadata
    """
    print(f"Loading HDF5 file: {hdf5_path}")
    
    with h5py.File(hdf5_path, 'r') as f:
        # Auto-detect reflectance data path
        data_path = None
        for key in f.keys():
            candidates = [
                f"{key}/Reflectance/Reflectance_Data",
                f"{key}/Reflectance_Data",
                f"{key}_Reflectance_Reflectance_Data"
            ]
            
            for candidate in candidates:
                if candidate in f:
                    data_path = candidate
                    print(f"Found reflectance data at: {data_path}")
                    break
            
            if data_path:
                break
        
        if data_path is None:
            raise ValueError(f"Could not find reflectance data in HDF5 file.")
        
        # Extract site code
        site_code = data_path.split('/')[0].replace('_Reflectance_Reflectance_Data', '')
        
        # Check full data shape before loading
        full_shape = f[data_path].shape
        print(f"Full dataset shape: {full_shape}")
        print(f"  Dimensions: ({full_shape[0]} × {full_shape[1]} × {full_shape[2]})")
        
        # Load all data or subset of bands
        if band_indices:
            print(f"Loading {len(band_indices)} selected bands...")
            # Extract specific bands from the 3rd dimension
            # HDF5 requires indices in increasing order
            sorted_indices = sorted(enumerate(band_indices), key=lambda x: x[1])
            sorted_band_indices = [idx for _, idx in sorted_indices]
            original_order = [i for i, _ in sorted_indices]
            
            # Load all spatial data for selected bands
            data = f[data_path][:, :, sorted_band_indices]
            
            # Reorder bands to match user's requested order
            reorder = np.argsort(original_order)
            data = data[:, :, reorder]
            
            # Transpose to (bands, dim1, dim2)
            data = np.transpose(data, (2, 0, 1))
        else:
            print(f"Loading all bands...")
            data = f[data_path][:]
            # Transpose to (bands, dim1, dim2)
            data = np.transpose(data, (2, 0, 1))
        
        print(f"Data shape after loading: {data.shape}")
        print(f"Data type: {data.dtype}")
        
        # Apply spatial transformations to correct orientation
        # For north-south flight: long dimension (dim1=12896) should be rows (north-south)
        # We have (bands, 12896, 1192) and want to keep it that way, just fix mirror
        print(f"Applying spatial transformations...")
        data = np.flip(data, axis=2)  # Flip horizontally to correct mirror image
        
        print(f"Final GeoTIFF shape: {data.shape} (bands, rows, cols)")
        print(f"  {data.shape[0]} bands × {data.shape[1]} rows (north-south) × {data.shape[2]} columns (across-track)")
        
        # Get wavelengths
        wavelengths = None
        wavelength_paths = [
            f'{site_code}/Reflectance/Metadata/Spectral_Data/Wavelength',
            'Reflectance/Metadata/Spectral_Data/Wavelength'
        ]
        
        for wl_path in wavelength_paths:
            if wl_path in f:
                all_wavelengths = f[wl_path][:]
                if band_indices:
                    # Sort indices for HDF5 access, then reorder to match user's order
                    sorted_indices = sorted(enumerate(band_indices), key=lambda x: x[1])
                    sorted_band_indices = [idx for _, idx in sorted_indices]
                    original_order = [i for i, _ in sorted_indices]
                    
                    wavelengths_sorted = all_wavelengths[sorted_band_indices]
                    reorder = np.argsort(original_order)
                    wavelengths = wavelengths_sorted[reorder]
                else:
                    wavelengths = all_wavelengths
                print(f"Wavelength range: {wavelengths[0]:.1f} - {wavelengths[-1]:.1f} nm")
                break
        
        # Extract spatial metadata
        crs, transform, metadata = extract_spatial_metadata(f, site_code)
        metadata['site_code'] = site_code
        
        if wavelengths is not None:
            metadata['wavelengths'] = wavelengths
    
    return data, wavelengths, crs, transform, metadata


def write_geotiff(data, output_path, crs=None, transform=None, wavelengths=None, 
                 nodata=-9999, compress='lzw'):
    """
    Write reflectance data to GeoTIFF.
    
    Args:
        data: 3D numpy array (bands, rows, cols)
        output_path: Output file path
        crs: Coordinate reference system
        transform: Affine transform
        wavelengths: Array of wavelengths for band descriptions
        nodata: NoData value
        compress: Compression method ('lzw', 'deflate', 'none')
    """
    num_bands, height, width = data.shape
    
    print(f"\nWriting GeoTIFF: {output_path}")
    print(f"  Bands: {num_bands}")
    print(f"  Size: {width} x {height} pixels")
    print(f"  Compression: {compress}")
    
    # Determine output data type
    if data.dtype == np.float64:
        dtype = rasterio.float32  # Reduce file size
        data = data.astype(np.float32)
    elif data.dtype == np.int16:
        dtype = rasterio.int16
    else:
        dtype = data.dtype
    
    with rasterio.open(
        output_path,
        'w',
        driver='GTiff',
        height=height,
        width=width,
        count=num_bands,
        dtype=dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
        compress=compress,
        tiled=True,
        blockxsize=256,
        blockysize=256
    ) as dst:
        # Write each band
        for i in range(num_bands):
            if (i + 1) % 50 == 0:
                print(f"  Writing band {i+1}/{num_bands}...")
            
            dst.write(data[i, :, :], i + 1)
            
            # Set band description with wavelength
            if wavelengths is not None and i < len(wavelengths):
                dst.set_band_description(i + 1, f'Band_{i+1}_{wavelengths[i]:.2f}nm')
            else:
                dst.set_band_description(i + 1, f'Band_{i+1}')
    
    print(f"Successfully wrote {output_path}")
    
    # Print file size
    file_size_mb = Path(output_path).stat().st_size / (1024 * 1024)
    print(f"File size: {file_size_mb:.1f} MB")


def main():
    parser = argparse.ArgumentParser(
        description='Convert NEON L1 HDF5 hyperspectral data to georeferenced GeoTIFF',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Convert entire hyperspectral cube
  python neon_hdf5_to_geotiff.py input.h5 -o output.tif
  
  # Convert specific bands (0-based indexing)
  python neon_hdf5_to_geotiff.py input.h5 -o rgb.tif --bands 50 30 15
  
  # Convert with specific compression
  python neon_hdf5_to_geotiff.py input.h5 -o output.tif --compress deflate
  
  # Convert subset of bands for visualization
  python neon_hdf5_to_geotiff.py input.h5 -o subset.tif --bands 10 20 30 40 50
        """
    )
    
    parser.add_argument('input', type=str, help='Input NEON L1 HDF5 file')
    parser.add_argument('-o', '--output', type=str, required=True,
                       help='Output GeoTIFF file path')
    parser.add_argument('--bands', type=int, nargs='+', default=None,
                       help='Specific band indices to extract (0-based). If not specified, all bands are exported.')
    parser.add_argument('--nodata', type=float, default=-9999,
                       help='NoData value (default: -9999)')
    parser.add_argument('--compress', type=str, default='lzw',
                       choices=['lzw', 'deflate', 'none'],
                       help='Compression method (default: lzw)')
    
    args = parser.parse_args()
    
    # Validate input
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)
    
    output_path = Path(args.output)
    if output_path.exists():
        response = input(f"Output file {output_path} already exists. Overwrite? (y/n): ")
        if response.lower() != 'y':
            print("Cancelled.")
            sys.exit(0)
    
    print("="*60)
    print("NEON HDF5 to GeoTIFF Converter")
    print("="*60)
    
    try:
        # Load data
        data, wavelengths, crs, transform, metadata = load_reflectance_data(
            input_path, 
            band_indices=args.bands
        )
        
        # Write GeoTIFF
        write_geotiff(
            data,
            output_path,
            crs=crs,
            transform=transform,
            wavelengths=wavelengths,
            nodata=args.nodata,
            compress=args.compress
        )
        
        print("\n" + "="*60)
        print("Conversion complete!")
        print("="*60)
        
        if crs:
            print(f"\nCRS: {crs}")
        else:
            print("\nWarning: No CRS found. You may need to define the coordinate system in ArcGIS Pro.")
        
    except Exception as e:
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
