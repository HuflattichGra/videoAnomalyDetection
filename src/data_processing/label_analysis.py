"""
Label analysis utilities for video anomaly detection datasets.
"""

import scipy.io
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os


def load_mat_labels(mat_file_path):
    """
    Load labels from .mat file.
    
    Args:
        mat_file_path (str): Path to the .mat file
        
    Returns:
        numpy.ndarray: Labels array
    """
    try:
        mat_data = scipy.io.loadmat(mat_file_path, squeeze_me=True)
        
        # Try common label field names
        for key in ['volLabel', 'vol', 'labels', 'gt']:
            if key in mat_data:
                return mat_data[key]
        
        # If no common key found, return the first non-metadata key
        for key, value in mat_data.items():
            if not key.startswith('__'):
                return value
                
        raise ValueError("No label data found in .mat file")
        
    except Exception as e:
        raise ValueError(f"Error loading .mat file {mat_file_path}: {str(e)}")


def analyze_label_distribution(labels, label_names=None):
    """
    Analyze the distribution of labels.
    
    Args:
        labels (array-like): Array of labels
        label_names (list, optional): Names for each label class
        
    Returns:
        dict: Label distribution statistics
    """
    labels = np.array(labels).flatten()
    unique_labels, counts = np.unique(labels, return_counts=True)
    
    distribution = {}
    for label, count in zip(unique_labels, counts):
        label_name = label_names[int(label)] if label_names else f"Class_{int(label)}"
        distribution[label_name] = {
            'count': int(count),
            'percentage': float(count / len(labels) * 100)
        }
    
    return distribution


def visualize_label_distribution(distribution, title="Label Distribution"):
    """
    Visualize label distribution as a bar chart.
    
    Args:
        distribution (dict): Label distribution from analyze_label_distribution
        title (str): Chart title
    """
    labels = list(distribution.keys())
    counts = [distribution[label]['count'] for label in labels]
    percentages = [distribution[label]['percentage'] for label in labels]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Count plot
    ax1.bar(labels, counts)
    ax1.set_title(f"{title} - Counts")
    ax1.set_ylabel("Count")
    ax1.tick_params(axis='x', rotation=45)
    
    # Percentage plot
    ax2.bar(labels, percentages)
    ax2.set_title(f"{title} - Percentages")
    ax2.set_ylabel("Percentage (%)")
    ax2.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.show()


def validate_labels_vs_video(mat_file_path, video_path):
    """
    Validate that label count matches video frame count.
    
    Args:
        mat_file_path (str): Path to the .mat label file
        video_path (str): Path to the corresponding video file
        
    Returns:
        dict: Validation results
    """
    # Load labels
    labels = load_mat_labels(mat_file_path)
    label_count = len(labels) if hasattr(labels, '__len__') else 1
    
    # Get video frame count
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    
    match = label_count == frame_count
    
    return {
        'label_count': label_count,
        'frame_count': frame_count,
        'match': match,
        'difference': abs(label_count - frame_count)
    }


def explore_mat_file_structure(mat_file_path):
    """
    Explore the structure of a .mat file.
    
    Args:
        mat_file_path (str): Path to the .mat file
        
    Returns:
        dict: File structure information
    """
    mat_data = scipy.io.loadmat(mat_file_path, squeeze_me=True)
    
    structure = {}
    for key, value in mat_data.items():
        if not key.startswith('__'):
            structure[key] = {
                'type': str(type(value)),
                'shape': getattr(value, 'shape', 'N/A'),
                'dtype': getattr(value, 'dtype', 'N/A')
            }
            
            # Add sample values for small arrays
            if hasattr(value, 'shape') and np.prod(value.shape) <= 10:
                structure[key]['values'] = value.tolist()
            elif hasattr(value, '__len__') and len(value) <= 10:
                structure[key]['values'] = str(value)
    
    return structure


def check_label_consistency(dataset_dir, label_dir):
    """
    Check consistency between dataset and label files.
    
    Args:
        dataset_dir (str): Directory containing video files
        label_dir (str): Directory containing label files
        
    Returns:
        list: List of inconsistencies found
    """
    inconsistencies = []
    
    for video_file in os.listdir(dataset_dir):
        if video_file.endswith('.avi'):
            video_path = os.path.join(dataset_dir, video_file)
            label_file = video_file.replace('.avi', '.mat')
            label_path = os.path.join(label_dir, label_file)
            
            if not os.path.exists(label_path):
                inconsistencies.append(f"Missing label file for {video_file}")
                continue
            
            try:
                validation = validate_labels_vs_video(label_path, video_path)
                if not validation['match']:
                    inconsistencies.append(
                        f"{video_file}: Frame count mismatch "
                        f"(video: {validation['frame_count']}, "
                        f"labels: {validation['label_count']})"
                    )
            except Exception as e:
                inconsistencies.append(f"Error processing {video_file}: {str(e)}")
    
    return inconsistencies
