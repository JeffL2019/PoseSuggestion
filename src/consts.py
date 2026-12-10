"""
Where the pipeline's files are kept.

Everything the pipeline needs is in data/library/, built by src/build_library.py.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIBRARY_DIR = ROOT / "data" / "library"
INDEX_PATH = LIBRARY_DIR / "index.faiss"          # FAISS index, one scene vector per photo
LABELS_PATH = LIBRARY_DIR / "labels.npz"          # photo name and zip file of each index row
EMBEDDINGS_PATH = LIBRARY_DIR / "embeddings.npz"  # the same scene vectors as an array
POSES_PATH = LIBRARY_DIR / "poses.npz"            # one pose per photo, looked up by name
