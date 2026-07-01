import cv2
import os
import numpy as np


"""
this is script is used to generate images out of a give video, to create the dataset
"""

# Function to extract frames from a video until reaching the desired frame count
def extract_frames(video_file, output_directory, frame_rate=2, name_offset=0):
    cap = cv2.VideoCapture(video_file)
    frame_count = 0

    # Create an output folder with a name corresponding to the video
    os.makedirs(output_directory, exist_ok=True)
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        frame_count += 1
        
        # Only extract frames at the desired frame rate
        if frame_count % int(cap.get(5) / frame_rate) == 0:
            output_file = f"{output_directory}/{frame_count + name_offset}.jpg"
            cv2.imwrite(output_file, frame)
            print(f"Frame {frame_count} has been extracted and saved as {output_file}")
    
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    video_file = "data/ostfaliaCupDataset/video/caudri2025_009.avi"
    output_directory = "data/ostfaliaCupDataset/images"
    
    extract_frames(video_file, output_directory, name_offset=25365)
