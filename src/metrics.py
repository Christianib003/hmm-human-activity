import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

def class_report(y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    df = pd.DataFrame({"Activity": labels, "Precision": prec, "Sensitivity": rec, "F1": f1, "Support": cm.sum(axis=1)})
    return df, cm
