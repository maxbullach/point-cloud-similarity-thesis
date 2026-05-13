# This file was written by Max Bullach with assistance from GitHub Copilot.

import os
from pathlib import Path

# List all possible locations where you might store ShapeNet on ANY of your devices
possible_paths = [
    # 1. Local WSL path (FASTEST - Recommended)
    "/home/max/cloudcompare/data/ShapeNet",
    
    # 2. Existing mount paths (slower)
    "/mnt/d/Data/ShapeNet", 
    "/mnt/c/Data/ShapeNet",
]

# The script will pick the first one that actually exists
SHAPENET_ROOT = None
for path in possible_paths:
    if os.path.exists(path):
        SHAPENET_ROOT = Path(path)
        break

if SHAPENET_ROOT is None:
    # Warning instead of Error, in case someone is running tests without data
    print("Warning: ShapeNet folder not found on this machine! Check paths in src/config.py.")
