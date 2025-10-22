import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def heatmap(matrix, xticklabels, yticklabels, title, path):
    plt.figure(figsize=(5,4))
    sns.heatmap(matrix, annot=True, fmt=".2f", xticklabels=xticklabels, yticklabels=yticklabels)
    plt.title(title); plt.tight_layout(); plt.savefig(path); plt.close()
