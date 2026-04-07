import sys
import os
sys.path.append(os.getcwd())

from src.clipper import Clipper
from pathlib import Path

def test_crop():
    downloads = list(Path("downloads").glob("*.mp4"))
    if not downloads:
        print("No videos found in downloads/")
        return
    
    video_path = downloads[0]
    print(f"Testing on video: {video_path.name}")
    
    clipper = Clipper()
    # Test on a 5 second chunk from 1 minute in
    center, _, _ = clipper._get_crop_center(video_path, 60, 65)
    print(f"Detected center X: {center}")
    
    if center > 0:
        print("SUCCESS: Face detected and center calculated.")
    else:
        print("FAILURE: No face detected or error (bbox center returned -1 or default).")

if __name__ == "__main__":
    test_crop()
