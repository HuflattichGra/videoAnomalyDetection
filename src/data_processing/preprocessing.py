"""
Data preprocessing utilities for video anomaly detection.
"""

import cv2
import os
import numpy as np
from torchvision import transforms


def get_default_transforms(augment=True):
    """
    Get default image transforms for training and testing.
    
    Args:
        augment (bool): Whether to apply data augmentation
        
    Returns:
        torchvision.transforms.Compose: Transform pipeline
    """
    if augment:
        return transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
            transforms.RandomGrayscale(p=0.1),
            transforms.GaussianBlur(kernel_size=(5, 5), sigma=(0.1, 2.0)),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def extract_frames_from_video(video_path, output_dir, frame_interval=1):
    """
    Extract frames from a video file.
    
    Args:
        video_path (str): Path to the video file
        output_dir (str): Directory to save extracted frames
        frame_interval (int): Interval between extracted frames
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % frame_interval == 0:
            frame_filename = f"frame_{saved_count:06d}.png"
            frame_path = os.path.join(output_dir, frame_filename)
            cv2.imwrite(frame_path, frame)
            saved_count += 1
        
        frame_count += 1
    
    cap.release()
    print(f"Extracted {saved_count} frames from {video_path}")


def get_video_info(video_path):
    """
    Get information about a video file.
    
    Args:
        video_path (str): Path to the video file
        
    Returns:
        dict: Video information including frame count, fps, duration
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")
    
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = frame_count / fps if fps > 0 else 0
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    cap.release()
    
    return {
        'frame_count': frame_count,
        'fps': fps,
        'duration': duration,
        'width': width,
        'height': height
    }


def resize_frames_in_directory(input_dir, output_dir, target_size=(224, 224)):
    """
    Resize all frames in a directory.
    
    Args:
        input_dir (str): Input directory containing frames
        output_dir (str): Output directory for resized frames
        target_size (tuple): Target size (width, height)
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for filename in os.listdir(input_dir):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)
            
            # Read and resize image
            image = cv2.imread(input_path)
            resized_image = cv2.resize(image, target_size)
            cv2.imwrite(output_path, resized_image)
    
    print(f"Resized frames saved to {output_dir}")
