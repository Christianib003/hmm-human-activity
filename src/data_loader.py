import pandas as pd
import numpy as np
import os
import glob
import zipfile
import io

def load_recording(zip_filepath):
    try:
        with zipfile.ZipFile(zip_filepath, 'r') as zf:
            # Read accelerometer data
            with zf.open('Accelerometer.csv') as f:
                df_accel = pd.read_csv(io.TextIOWrapper(f, 'utf-8'))
                df_accel.rename(columns={
                    'x': 'accel_x', 'y': 'accel_y', 'z': 'accel_z'
                }, inplace=True)

            # Read gyroscope data
            with zf.open('Gyroscope.csv') as f:
                df_gyro = pd.read_csv(io.TextIOWrapper(f, 'utf-8'))
                df_gyro.rename(columns={
                    'x': 'gyro_x', 'y': 'gyro_y', 'z': 'gyro_z'
                }, inplace=True)
        
        # Merge on 'time'
        merged_df = pd.merge(df_accel, df_gyro, on='time', how='inner', 
                             suffixes=('_accel', '_gyro'))
        
        if merged_df.empty:
            return pd.DataFrame()

        # Trim the data
        min_time = merged_df['time'].min()
        max_time = merged_df['time'].max()
        
        start_time = min_time + 1.0
        end_time = max_time - 2.0
        
        # Handle recordings that are too short (less than 3s)
        if start_time >= end_time:
            return pd.DataFrame()
            
        trimmed_df = merged_df[
            (merged_df['time'] >= start_time) & 
            (merged_df['time'] <= end_time)
        ].copy()
        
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