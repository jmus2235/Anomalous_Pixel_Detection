Anomalous Pixel Detection Python script and HDF5 to RGB conversion script:
1) HSI_spike_detection_anomaly_QA_code.py: extract anomalous pixels from a BRDF flight line into a binary geotiff with values of 1 = anomalous pixel and 0 = no data
2) HDF5_to_geotiff_conversion.py: export bands 52, 34 and 18 into an RGB geotiff. 

Requires the Python packages h5py, numpy and rasterio.

HSI_spike_detection_anomaly_QA_code.py
- Adjust the parameters to increase or decrease detection sensitivity. 
- Sample command:

      python HSI_spike_detection_anomaly_QA_code.py "C:\Users\Username\Documents\Python_Scripts\Anomalous_Pixel_Detection\data\2022_FullSite_D16_2022_ABBY_5_L1_Spectrometer_BidirectionalReflectanceH5_2022071115_NEON_D16_ABBY_DP1_L020-1_20220711_bidirectional_reflectance.h5" -o anomalous_pixels_line_20_v1.tif --min-spike-height 800 --spike-multiplier 8 --min-neighbor-avg 600

HSI_spike_detection_anomaly_QA_code.py parameter descriptions:

  --spike-multiplier (default: 10.0)
  
  How many times brighter a pixel must be compared to its neighboring bands to be flagged as anomalous. Lower values (e.g., 8) = more sensitive detection; higher values (e.g., 15) = only detect extreme spikes.
      
  --min-spike-height (default: 1000.0)
  
  Minimum absolute brightness value required for spike detection. Prevents flagging dim pixels that have high ratios but low absolute values. Lower values (e.g., 800) catch smaller spikes; higher values (e.g., 1500) only detect bright detector artifacts.
  
  --min-neighbor-avg (default: 700.0)
  
  Minimum average brightness of neighboring bands required for comparison. Prevents false positives in low-signal regions (atmospheric absorption bands, shadowed areas) where near-zero neighbor values create artificially high ratios. Lower values (e.g., 500) = more detections; higher values (e.g., 1000) = conservative, high-confidence detections only.
 
-----
 
HDF5_to_geotiff_conversion.py
- Sample command:

      python HDF5_to_geotiff_conversion.py "C:\Users\jmusinsky\Documents\Python Scripts\Anomalous_Pixel_Detection\data\2022_FullSite_D16_2022_ABBY_5_L1_Spectrometer_BidirectionalReflectanceH5_2022071115_NEON_D16_ABBY_DP1_L020-1_20220711_bidirectional_reflectance.h5" -o ABBY_RGB_Line20.tif --bands 52 34 18

