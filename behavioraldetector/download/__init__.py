"""
Main application script with automatic large file download.
"""

import os
from pathlib import Path
from .download_utils import ensure_files, load_file_manifest


# Get the directory where this __init__.py file is located
MODULE_DIR = Path(__file__).parent

print("Ensuring required files are present...")

# Load file manifest from JSON config (relative to this module)
file_manifest = load_file_manifest(MODULE_DIR / "file_manifest.json")

if ensure_files(file_manifest):
    print("\n✓ All required files are present.\n")
else:
    print("\n⚠ Warning: Some files could not be downloaded.")
    print("The application may not function correctly.")
