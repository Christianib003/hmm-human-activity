import pandas as pd
import numpy as np
import os
import glob
import zipfile
import io


def load_recording(zip_filepath):
    try:
        df_accel, df_gyro = pd.DataFrame(), pd.DataFrame()
        
        with zipfile.ZipFile(zip_filepath, 'r') as zf:
            # Read accelerometer data if it exists
            if 'Accelerometer.csv' in zf.namelist():
                with zf.open('Accelerometer.csv') as f:
                    df_accel = pd.read_csv(io.TextIOWrapper(f, 'utf-8'))
                    df_accel.rename(columns={
                        'x': 'accel_x', 'y': 'accel_y', 'z': 'accel_z'
                    }, inplace=True)

            # Read gyroscope data if it exists
            if 'Gyroscope.csv' in zf.namelist():
                with zf.open('Gyroscope.csv') as f:
                    df_gyro = pd.read_csv(io.TextIOWrapper(f, 'utf-8'))
                    df_gyro.rename(columns={
                        'x': 'gyro_x', 'y': 'gyro_y', 'z': 'gyro_z'
                    }, inplace=True)
        
        if df_accel.empty or df_gyro.empty:
            print(f"SKIPPED (Missing Accel or Gyro file): {os.path.basename(zip_filepath)}")
            return pd.DataFrame()

        # Use an 'outer' merge to keep all timestamps
        merged_df = pd.merge(df_accel, df_gyro, on='time', how='outer', 
                             suffixes=('_accel', '_gyro'))
        
        merged_df.sort_values(by='time', inplace=True)
        
        merged_df.interpolate(method='linear', inplace=True)
        
        merged_df.dropna(inplace=True)
        
        if merged_df.empty:
            print(f"SKIPPED (merge/interpolate failed): {os.path.basename(zip_filepath)}")
            return pd.DataFrame()

        time_col = 'seconds_elapsed_accel'
        if time_col not in merged_df.columns and 'seconds_elapsed_gyro' in merged_df.columns:
            time_col = 'seconds_elapsed_gyro' # Fallback
        elif time_col not in merged_df.columns:
            print(f"SKIPPED (Missing seconds_elapsed col): {os.path.basename(zip_filepath)}")
            return pd.DataFrame()

        # Trim the data
        min_time = merged_df[time_col].min()
        max_time = merged_df[time_col].max()
        
        start_time = min_time + 1.0
        end_time = max_time - 2.0
        
        if start_time >= end_time:
            print(f"SKIPPED (too short, <= 3s): {os.path.basename(zip_filepath)}")
            return pd.DataFrame()
            
        trimmed_df = merged_df[
            (merged_df[time_col] >= start_time) & 
            (merged_df[time_col] <= end_time)
        ].copy()
        
        trimmed_df['seconds'] = trimmed_df[time_col]
        
        cols_to_drop = ['time', 'seconds_elapsed_accel', 'seconds_elapsed_gyro']
        trimmed_df = trimmed_df.drop(columns=[c for c in cols_to_drop if c in trimmed_df.columns])
        
        # Reset index for clean dataframes
        trimmed_df.reset_index(drop=True, inplace=True)
        
        return trimmed_df

    except Exception as e:
        print(f"Error loading {zip_filepath}: {e}")
        return pd.DataFrame()


def process_data_directory(directory_path):
    zip_files = glob.glob(os.path.join(directory_path, "*.zip"))
    data_list = []
    
    for filepath in zip_files:
        # Extract state from filename
        basename = os.path.basename(filepath)
        try:
            state = basename.split('_')[1]
        except IndexError:
            print(f"Skipping file with unexpected name format: {basename}")
            continue
            
        df = load_recording(filepath)
        
        # Only add if the recording was valid and not empty after trimming
        if not df.empty:
            data_list.append((df, state))
            
    return data_list