import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


def plot_transition_matrix(model, labels):
    """
    Plots the HMM's transition matrix (A) as a heatmap.
    """
    # Get the transition matrix (A)
    trans_mat = model.transmat_
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        trans_mat, 
        annot=True, 
        fmt='.3f',
        cmap='Blues',
        xticklabels=labels,
        yticklabels=labels
    )
    plt.title('HMM Transition Probabilities (A)', fontsize=16)
    plt.xlabel('To State', fontsize=12)
    plt.ylabel('From State', fontsize=12)
    plt.show()

def plot_decoded_sequence(true_labels, predicted_labels, class_names):
    """
    Plots a comparison of the true vs. predicted activity sequence.
    
    true_labels: A single sequence of encoded true labels (e.g., [0, 0, 1, 1...])
    predicted_labels: A single sequence of encoded predicted labels
    class_names: The list of string names (e.g., ['Jumping', 'Standing'...])
    """
    if len(true_labels) == 0 or len(predicted_labels) == 0:
        print("Cannot plot empty sequence.")
        return

    min_len = min(len(true_labels), len(predicted_labels))
    true_labels = true_labels[:min_len]
    predicted_labels = predicted_labels[:min_len]

    num_labels = len(class_names)
    
    fig, ax = plt.subplots(figsize=(18, 6))
    
    ax.plot(true_labels, 'o-', label='True Activity (Ground Truth)', 
            alpha=0.7, markersize=8)
    
    ax.plot(predicted_labels, 'x--', label='Predicted Activity (Viterbi)', 
            alpha=0.7, markersize=8, color='red')
    
    ax.set_title('HMM Decoding: True vs. Predicted Activity', fontsize=16)
    ax.set_xlabel('Time Window', fontsize=12)
    ax.set_ylabel('Activity State', fontsize=12)
    
    ax.set_yticks(np.arange(num_labels))
    ax.set_yticklabels(class_names)
    
    ax.legend(loc='best')
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()
    

def plot_confusion_matrix(Z_true_flat, Z_pred_flat, class_names):
    """
    Plots a confusion matrix as a heatmap.
    """
    cm = confusion_matrix(Z_true_flat, Z_pred_flat)
    
    cm_percent = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-6)
    
    labels = (
        np.asarray(
            [f"{count}\n({percent:.1%})" for count, percent in zip(cm.flatten(), cm_percent.flatten())]
        )
    ).reshape(cm.shape)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm_percent,  # Plot percentages for the color scale
        annot=labels,  # Show the counts and percentages
        fmt='',        # Use the custom labels
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.title('Confusion Matrix', fontsize=16)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.show()