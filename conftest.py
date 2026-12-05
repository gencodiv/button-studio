import os
import sys

# Make the package importable when running pytest from the repo root without
# an editable install (e.g. `python -m pytest`).
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
