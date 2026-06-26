import re
from pathlib import Path
import torch

def get_latest_model(directory=".", prefix="trained_kalmannet"):
    """
    Finds and returns the path to the model with the highest version number.
    Looks for files matching {prefix}_vX.pth. If none are found, falls back
    to looking for {prefix}.pth.
    """
    directory_path = Path(directory)
    pattern = re.compile(rf"{prefix}_v(\d+)\.pth$")
    
    highest_version = -1
    latest_model_path = None
    
    if directory_path.exists():
        for file_path in directory_path.glob(f"{prefix}_v*.pth"):
            match = pattern.match(file_path.name)
            if match:
                version = int(match.group(1))
                if version > highest_version:
                    highest_version = version
                    latest_model_path = file_path
                    
    # Fallback to the original unversioned file if no versions exist yet
    if latest_model_path is None:
        fallback_path = directory_path / f"{prefix}.pth"
        if fallback_path.exists():
            return fallback_path
        
        # Another fallback based on some hardcoded paths in the codebase
        fallback_dir2 = directory_path / "Test1 new para" / f"{prefix}.pth"
        if fallback_dir2.exists():
            return fallback_dir2
            
    return latest_model_path

def save_versioned_model(state_dict, directory=".", prefix="trained_kalmannet"):
    """
    Saves the model state_dict with an auto-incrementing version number.
    e.g., trained_kalmannet_v1.pth, trained_kalmannet_v2.pth.
    Returns the path it was saved to.
    """
    directory_path = Path(directory)
    directory_path.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(rf"{prefix}_v(\d+)\.pth$")
    
    highest_version = 0
    for file_path in directory_path.glob(f"{prefix}_v*.pth"):
        match = pattern.match(file_path.name)
        if match:
            version = int(match.group(1))
            if version > highest_version:
                highest_version = version
                
    next_version = highest_version + 1
    save_path = directory_path / f"{prefix}_v{next_version}.pth"
    
    torch.save(state_dict, save_path)
    return save_path
