import sys, pathlib
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))

from src.config import CFG
print("Config OK:", CFG)
try:
    import numpy, pandas, scipy, sklearn, matplotlib, hmmlearn
    print("Imports OK")
except Exception as e:
    print("Import error:", e)
