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


def compute_startprob(Z_sequences_encoded, n_states):
    """
    Calculates the supervised initial state probabilities (pi)
    by counting the first state of each training sequence.
    """
    startprob = np.zeros(n_states)
    
    for z_seq in Z_sequences_encoded:
        if len(z_seq) > 0:
            start_state = z_seq[0]
            startprob[start_state] += 1
            
    # Normalize to get probabilities
    startprob = startprob / np.sum(startprob)
    return startprob

def compute_transmat(Z_sequences_encoded, n_states):
    """
    Calculates the supervised transition matrix (A)
    by counting all transitions in the training data.
    """
    transmat = np.zeros((n_states, n_states))
    
    for z_seq in Z_sequences_encoded:
        for i in range(len(z_seq) - 1):
            from_state = z_seq[i]
            to_state = z_seq[i+1]
            transmat[from_state, to_state] += 1
            
    # Normalize each row to get probabilities
    # Add a small value (1e-6) to avoid division by zero if a state never transitions
    row_sums = transmat.sum(axis=1) + 1e-6
    transmat = transmat / row_sums[:, np.newaxis]
    return transmat

def compute_means(X_concat, Z_concat_encoded, n_states):
    """
    Calculates the supervised means for the emission probabilities (B)
    by averaging the features for each state.
    """
    n_features = X_concat.shape[1]
    means = np.zeros((n_states, n_features))
    
    for i in range(n_states):
        # Find all feature vectors that correspond to state 'i'
        state_features = X_concat[Z_concat_encoded == i]
        
        if len(state_features) > 0:
            means[i, :] = np.mean(state_features, axis=0)
            
    return means


def train_supervised_hmm(X_train_concat, Z_train_encoded, train_lengths, n_states, n_iter=100):
    """
    Instantiates and trains a Gaussian HMM using SUPERVISED initialization
    ONLY for the emission means.
    """
    print(f"Training SUPERVISED HMM with {n_states} hidden states (Means-Only)...")
    
    # --- 1. Calculate supervised parameters (MEANS ONLY) ---
    print("Calculating supervised B (means)...")
    
    # Flatten Z for mean calculation
    Z_train_concat = np.concatenate(Z_train_encoded)
    
    # We only compute the means
    means = compute_means(X_train_concat, Z_train_concat, n_states)
    
    # --- 2. Instantiate the model ---
    model = hmm.GaussianHMM(
        n_components=n_states, 
        covariance_type="diag",
        n_iter=n_iter,
        tol=1e-2,
        random_state=42,
        verbose=True,
        # We will initialize 's', 't', and 'c' from scratch
        # but NOT 'm' (means)
        init_params="stc" 
    )
    
    # --- 3. Manually set ONLY the means ---
    model.means_ = means
    
    # --- 4. Train the model ---
    # The .fit() call will now:
    # - KEEP our supervised 'means_' as the starting point
    # - RANDOMLY initialize 'startprob_', 'transmat_', 'covars_'
    # - Fine-tune ALL of them.
    print("Fine-tuning model (learning s, t, c from scratch)...")
    model.fit(X_train_concat, train_lengths)
    
    print("Supervised (Means-Only) HMM training complete.")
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