import sys, pathlib, os, time, platform
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")


def try_import(name: str):
    t = time.time()
    try:
        __import__(name)
        dt = time.time() - t
        print(f"✓ Imported {name} in {dt:.2f}s")
    except Exception as e:
        print(f"✗ Failed to import {name}: {e}")

def main():
    print(f"Project root: {ROOT}")
    print(f"Python: {platform.python_version()}  ({sys.executable})")
    # project config
    from src.config import CFG  # noqa: F401
    print("✓ Loaded src.config.CFG")
    # heavy libs
    for pkg in ["numpy","pandas","scipy","sklearn","matplotlib","hmmlearn","seaborn","ipykernel","jupyter"]:
        try_import(pkg)
    print("Sanity check complete.")

if __name__ == "__main__":
    main()
