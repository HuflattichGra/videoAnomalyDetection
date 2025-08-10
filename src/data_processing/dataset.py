"""
Dataset classes for video anomaly detection.
"""

import os
import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
import random


class VideoFrameDataset(Dataset):
    """
    Dataset for loading video frames from image sequences.
    
    Args:
        root_dir (str): Root directory containing class folders
        transform (callable, optional): Transform to apply to frames
        sequence_length (int): Number of frames per sequence
        sampling_strategy (str): Frame sampling strategy ('uniform', 'random')
    """
    
    def __init__(self, root_dir, transform=None, sequence_length=16, sampling_strategy='uniform'):
        self.root_dir = root_dir
        self.transform = transform
        self.sequence_length = sequence_length
        self.sampling_strategy = sampling_strategy
        
        # Get class names
        self.classes = sorted(os.listdir(root_dir))
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        # Collect video sequences
        self.video_frames = []
        self.labels = []
        self._load_sequences()

    def _load_sequences(self):
        """Load all video sequences from the dataset."""
        for class_idx, class_name in enumerate(self.classes):
            class_dir = os.path.join(self.root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
                
            # Group frames by video ID
            videos = {}
            for file_name in sorted(os.listdir(class_dir)):
                if file_name.endswith('.png'):
                    video_id = file_name.split('_')[0]
                    if video_id not in videos:
                        videos[video_id] = []
                    videos[video_id].append(os.path.join(class_dir, file_name))
            
            # Filter videos with sufficient frames
            for video_id, frames in videos.items():
                if len(frames) >= self.sequence_length:
                    self.video_frames.append(frames)
                    self.labels.append(class_idx)

    def __len__(self):
        return len(self.video_frames)

    def __getitem__(self, idx):
        frames_paths = self.video_frames[idx]
        label = self.labels[idx]
        
        # Sample frames based on strategy
        if self.sampling_strategy == 'uniform':
            selected_frames = self._uniform_sampling(frames_paths)
        elif self.sampling_strategy == 'random':
            selected_frames = self._random_sampling(frames_paths)
        else:
            raise ValueError(f"Unknown sampling strategy: {self.sampling_strategy}")
        
        # Load and transform frames
        frames = []
        for img_path in selected_frames:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            frames.append(image)
        
        frames = torch.stack(frames)
        return frames, label

    def _uniform_sampling(self, frames_paths):
        """Uniformly sample frames from the sequence."""
        if len(frames_paths) > self.sequence_length:
            step = len(frames_paths) // self.sequence_length
            selected_frames = frames_paths[::step][:self.sequence_length]
        else:
            selected_frames = frames_paths[:self.sequence_length]
        
        # Pad if necessary
        while len(selected_frames) < self.sequence_length:
            selected_frames.append(selected_frames[-1])
            
        return selected_frames

    def _random_sampling(self, frames_paths):
        """Randomly sample frames from the sequence."""
        if len(frames_paths) > self.sequence_length:
            start_idx = random.randint(0, len(frames_paths) - self.sequence_length)
            selected_frames = frames_paths[start_idx:start_idx + self.sequence_length]
        else:
            selected_frames = frames_paths[:self.sequence_length]
            # Pad if necessary
            while len(selected_frames) < self.sequence_length:
                selected_frames.append(selected_frames[-1])
                
        return selected_frames

    def get_class_distribution(self):
        """Get the distribution of classes in the dataset."""
        class_counts = {}
        for label in self.labels:
            class_name = self.classes[label]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        return class_counts
