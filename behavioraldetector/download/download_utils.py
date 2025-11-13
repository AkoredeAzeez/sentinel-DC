import os
import json
import requests
from pathlib import Path


# Get the directory where this module is located
MODULE_DIR = Path(__file__).parent
# Get the project root (parent of the download module)
PROJECT_ROOT = MODULE_DIR.parent


def download_file(url, local_path, show_progress=True):
    """
    Download a file from URL if it doesn't exist locally.
    
    Args:
        url: Direct download URL
        local_path: Local file path where file should be saved
        show_progress: Whether to display download progress
        
    Returns:
        bool: True if file exists/downloaded successfully, False otherwise
    """
    local_path = Path(local_path)
    
    if local_path.exists():
        print(f"✓ File already exists: {local_path}")
        return True
    
    print(f"Downloading {local_path.name}...")
    
    try:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        block_size = 8192
        downloaded = 0
        
        with open(local_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=block_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    
                    if show_progress and total_size > 0:
                        percent = (downloaded / total_size) * 100
                        bar_length = 40
                        filled = int(bar_length * downloaded / total_size)
                        bar = '█' * filled + '░' * (bar_length - filled)
                        print(f'\r[{bar}] {percent:.1f}% ({downloaded}/{total_size} bytes)', end='')
        
        if show_progress and total_size > 0:
            print()
        
        print(f"✓ Downloaded: {local_path}")
        return True
        
    except Exception as e:
        print(f"✗ Error downloading {local_path.name}: {e}")
        if local_path.exists():
            local_path.unlink()
        return False


def ensure_files(file_manifest):
    """
    Ensure all required files are present, downloading if necessary.
    
    Args:
        file_manifest: Dict mapping local paths to download URLs
        
    Returns:
        bool: True if all files are available, False otherwise
    """
    all_present = True
    
    for local_path, url in file_manifest.items():
        # Resolve paths relative to project root
        absolute_path = PROJECT_ROOT / local_path
        if not download_file(url, absolute_path):
            all_present = False
    
    return all_present


def load_file_manifest(manifest_path=None):
    """
    Load large file manifest from JSON config file.
    
    Args:
        manifest_path: Path to the JSON manifest file (absolute or relative to module).
                      If None, defaults to file_manifest.json in the module directory.
        
    Returns:
        dict: Dictionary mapping local paths to download URLs
    """
    if manifest_path is None:
        manifest_path = MODULE_DIR / "file_manifest.json"
    else:
        manifest_path = Path(manifest_path)
        # If not absolute, resolve relative to module directory
        if not manifest_path.is_absolute():
            manifest_path = MODULE_DIR / manifest_path
    
    if not manifest_path.exists():
        print(f"Warning: Manifest file not found: {manifest_path}")
        return {}
    
    with open(manifest_path, 'r') as f:
        config = json.load(f)
    
    return config.get("large_files", {})
