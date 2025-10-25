import pandas as pd
import numpy as np
from scipy import stats
from scipy.fft import fft, fftfreq


def get_time_domain_features(window, sensor_cols):
    """Calculates time-domain features for a single window."""
    features = {}
    
    for col in sensor_cols:
        features[f'{col}_mean'] = window[col].mean()
        features[f'{col}_std'] = window[col].std()
        features[f'{col}_var'] = window[col].var()
    
    # Signal Magnitude Area (SMA)
    sma_accel = np.sum(np.abs(window[['accel_x', 'accel_y', 'accel_z']]).values, axis=1).mean()
    sma_gyro = np.sum(np.abs(window[['gyro_x', 'gyro_y', 'gyro_z']]).values, axis=1).mean()
    features['sma_accel'] = sma_accel
    features['sma_gyro'] = sma_gyro
    
    # Correlation between axes
    features['corr_accel_xy'] = window['accel_x'].corr(window['accel_y'])
    features['corr_accel_xz'] = window['accel_x'].corr(window['accel_z'])
    features['corr_accel_yz'] = window['accel_y'].corr(window['accel_z'])
    
    # Handle potential NaN from correlation (if variance is zero)
    return pd.Series(features).fillna(0)


def get_frequency_domain_features(window, sensor_cols, sampling_rate):
    """Calculates frequency-domain features for a single window."""
    features = {}
    n = len(window)
    if n == 0:
        return pd.Series(features)
        
    T = 1.0 / sampling_rate
    
    for col in sensor_cols:
        # Perform FFT
        yf = fft(window[col].values)
        xf = fftfreq(n, T)[:n//2]
        
        # Get magnitudes
        magnitudes = 2.0/n * np.abs(yf[0:n//2])
        
        # Spectral Energy
        features[f'{col}_spectral_energy'] = np.sum(magnitudes**2) / n
        
        # Dominant Frequency
        if len(magnitudes) > 0:
            features[f'{col}_dominant_freq'] = xf[np.argmax(magnitudes)]
        else:
            features[f'{col}_dominant_freq'] = 0
            
    return pd.Series(features)


def extract_features_from_list(data_list, window_size_sec, overlap_ratio):
    """
    Applies a sliding window to each recording, calculates features for
    each window, and returns the final feature sequences (X) and labels (Z).
    """
    sensor_cols = ['accel_x', 'accel_y', 'accel_z', 'gyro_x', 'gyro_y', 'gyro_z']
    X_sequences = [] # List of feature DataFrames, one per recording
    Z_sequences = [] # List of label arrays, one per recording
    
    for df, label in data_list:
        if df.empty:
            continue
            
        # 1. Calculate sampling rate for this specific recording
        time_diff = df['time'].diff().mean()
        if time_diff == 0 or pd.isna(time_diff):
            continue # Skip if time data is bad
            
        sampling_rate = 1.0 / time_diff
        
        # 2. Convert time-based window to sample-based
        window_size = int(window_size_sec * sampling_rate)
        step_size = int(window_size * (1.0 - overlap_ratio))

        if window_size == 0 or step_size == 0:
            continue # Skip if recording is too short

        # 3. Apply sliding window
        window_features_list = []
        for start in range(0, len(df) - window_size + 1, step_size):
            end = start + window_size
            window = df.iloc[start:end]
            
            if window.empty:
                continue

            # Calculate features for this window
            time_feats = get_time_domain_features(window, sensor_cols)
            freq_feats = get_frequency_domain_features(window, sensor_cols, sampling_rate)
            
            # Combine all features for the window
            all_feats = pd.concat([time_feats, freq_feats])
            window_features_list.append(all_feats)
        
        # 4. Store the sequence of features for this recording
        if window_features_list:
            X_sequences.append(pd.concat(window_features_list, axis=1).T)
            # Create a corresponding label sequence
            Z_sequences.append(np.array([label] * len(window_features_list)))
            
    return X_sequences, Z_sequences