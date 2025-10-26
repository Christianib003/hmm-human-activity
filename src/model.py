import numpy as np
from hmmlearn import hmm
from sklearn.preprocessing import LabelEncoder

def prepare_data_for_hmm(X_sequences, Z_sequences, label_encoder_to_use=None):
    """
    Prepares data for hmmlearn:
    1. Encodes string labels (e.g., 'Walking') into integers (e.g., 0).
    2. Concatenates all feature sequences into one giant array for .fit().
    3. Keeps track of the length of each sequence for .predict().
    
    Args:
        X_sequences (list): List of feature DataFrames (our observations).
        Z_sequences (list): List of label arrays (our hidden states).
        label_encoder_to_use (LabelEncoder, optional): A pre-fitted encoder to use.
    
    Returns:
        tuple: (X_concat, Z_sequences_encoded, lengths, label_encoder)
    """
    
    Z_flat = np.concatenate(Z_sequences)
    
    if label_encoder_to_use is None:
        label_encoder = LabelEncoder()
        label_encoder.fit(Z_flat)
    else:
        label_encoder = label_encoder_to_use
        
    Z_sequences_encoded = [label_encoder.transform(z) for z in Z_sequences]
    
    X_concat = np.concatenate(X_sequences)
    
    lengths = [len(seq) for seq in X_sequences]
    
    return X_concat, Z_sequences_encoded, lengths, label_encoder


def train_hmm(X_concat, lengths, n_states, n_iter=100):
    """
    Instantiates and trains a Gaussian HMM.
    
    n_states: The number of hidden states (e.g., 4 for our activities).
    X_concat: A single [n_samples, n_features] array of all training data.
    lengths: A list of the lengths of each original sequence.
    """
    print(f"Training HMM with {n_states} hidden states...")
    
    model = hmm.GaussianHMM(
        n_components=n_states, 
        covariance_type="diag",
        n_iter=n_iter,
        tol=1e-2, 
        random_state=42,
        verbose=True 
    )
    
    # Train the Baum-Welch model
    model.fit(X_concat, lengths)
    
    print("HMM training complete.")
    return model


def decode_sequences(model, X_sequences):
    """
    Decodes the most likely state sequence for a list of
    observation sequences using the Viterbi algorithm.
    """
    predicted_sequences = []
    print(f"Decoding {len(X_sequences)} sequences with Viterbi...")
    
    for X in X_sequences:
        try:
            log_prob, state_sequence = model.decode(X, algorithm="viterbi")
            predicted_sequences.append(state_sequence)
        except Exception as e:
            print(f"Warning: Could not decode a sequence. Error: {e}")
            predicted_sequences.append(np.array([]))
            
    print("Decoding complete.")
    return predicted_sequences