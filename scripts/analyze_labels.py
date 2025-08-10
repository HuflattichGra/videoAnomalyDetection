"""
Enhanced label analysis tool for video anomaly detection datasets.

This script combines and improves upon the functionality from mat_read.py,
providing comprehensive analysis of .mat label files and video datasets.
"""

import argparse
import os
import scipy.io
import matplotlib.pyplot as plt
import numpy as np
import cv2
from pathlib import Path


def load_and_analyze_mat_file(mat_file_path, visualize=False):
    """
    Load and analyze a .mat file containing video labels.
    
    Args:
        mat_file_path (str): Path to the .mat file
        visualize (bool): Whether to create visualizations
    
    Returns:
        dict: Analysis results
    """
    print(f"\nAnalyzing: {mat_file_path}")
    print("=" * 50)
    
    try:
        # Load .mat file
        mat_data = scipy.io.loadmat(mat_file_path, squeeze_me=True)
        
        # Find label data (try common field names)
        label_data = None
        label_key = None
        for key in ['volLabel', 'vol', 'labels', 'gt']:
            if key in mat_data:
                label_data = mat_data[key]
                label_key = key
                break
        
        if label_data is None:
            # Use first non-metadata key
            for key, value in mat_data.items():
                if not key.startswith('__'):
                    label_data = value
                    label_key = key
                    break
        
        if label_data is None:
            raise ValueError("No label data found in .mat file")
        
        print(f"Found label data in field: '{label_key}'")
        print(f"Data type: {type(label_data)}")
        print(f"Shape: {getattr(label_data, 'shape', 'N/A')}")
        
        # Analyze the data
        results = {
            'file_path': mat_file_path,
            'label_key': label_key,
            'data_type': str(type(label_data)),
            'shape': getattr(label_data, 'shape', None)
        }
        
        # Handle different data types
        if hasattr(label_data, 'shape'):
            # Array-like data
            flat_data = label_data.flatten()
            
            results.update({
                'total_elements': len(flat_data),
                'min_value': float(np.min(flat_data)),
                'max_value': float(np.max(flat_data)),
                'unique_values': np.unique(flat_data).tolist(),
                'value_counts': {}
            })
            
            # Count occurrences of each unique value
            unique_vals, counts = np.unique(flat_data, return_counts=True)
            for val, count in zip(unique_vals, counts):
                results['value_counts'][str(val)] = int(count)
            
            print(f"Total elements: {len(flat_data)}")
            print(f"Value range: {results['min_value']} to {results['max_value']}")
            print(f"Unique values: {results['unique_values']}")
            print("Value distribution:")
            for val, count in results['value_counts'].items():
                percentage = (count / len(flat_data)) * 100
                print(f"  {val}: {count} ({percentage:.1f}%)")
            
            # Visualize first element if it's 2D
            if visualize and len(label_data.shape) >= 2:
                try:
                    if len(label_data.shape) == 3:
                        # 3D array, show first frame
                        first_frame = label_data[0]
                    else:
                        # 2D array
                        first_frame = label_data
                    
                    plt.figure(figsize=(10, 6))
                    plt.subplot(1, 2, 1)
                    plt.imshow(first_frame, cmap='gray')
                    plt.title(f"First Frame/Element\nShape: {first_frame.shape}")
                    plt.colorbar()
                    
                    plt.subplot(1, 2, 2)
                    plt.hist(flat_data, bins=50, alpha=0.7)
                    plt.title("Value Distribution")
                    plt.xlabel("Value")
                    plt.ylabel("Frequency")
                    
                    plt.tight_layout()
                    plt.show()
                    
                except Exception as e:
                    print(f"Visualization failed: {e}")
        
        else:
            # Scalar or other data types
            results.update({
                'value': str(label_data),
                'total_elements': 1
            })
            print(f"Value: {label_data}")
        
        return results
        
    except Exception as e:
        error_msg = f"Error analyzing {mat_file_path}: {str(e)}"
        print(error_msg)
        return {'error': error_msg, 'file_path': mat_file_path}


def get_video_frame_count(video_path):
    """Get the number of frames in a video file."""
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")
        
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return frame_count
    except Exception as e:
        print(f"Error reading video {video_path}: {e}")
        return None


def validate_video_label_correspondence(video_path, mat_path):
    """
    Validate that video and label file have corresponding frame counts.
    
    Args:
        video_path (str): Path to video file
        mat_path (str): Path to .mat label file
    
    Returns:
        dict: Validation results
    """
    print(f"\nValidating correspondence:")
    print(f"Video: {video_path}")
    print(f"Labels: {mat_path}")
    
    # Get video frame count
    video_frames = get_video_frame_count(video_path)
    if video_frames is None:
        return {'error': 'Failed to read video file'}
    
    # Get label count
    try:
        mat_data = scipy.io.loadmat(mat_path, squeeze_me=True)
        
        # Find label data
        label_data = None
        for key in ['volLabel', 'vol', 'labels', 'gt']:
            if key in mat_data:
                label_data = mat_data[key]
                break
        
        if label_data is None:
            for key, value in mat_data.items():
                if not key.startswith('__'):
                    label_data = value
                    break
        
        if label_data is None:
            return {'error': 'No label data found in .mat file'}
        
        # Count labels
        if hasattr(label_data, '__len__'):
            label_count = len(label_data)
        else:
            label_count = 1
        
    except Exception as e:
        return {'error': f'Failed to read label file: {e}'}
    
    # Compare counts
    match = video_frames == label_count
    difference = abs(video_frames - label_count)
    
    results = {
        'video_frames': video_frames,
        'label_count': label_count,
        'match': match,
        'difference': difference,
        'video_path': video_path,
        'mat_path': mat_path
    }
    
    print(f"Video frames: {video_frames}")
    print(f"Label count: {label_count}")
    print(f"Match: {'✓' if match else '✗'}")
    if not match:
        print(f"Difference: {difference} frames")
    
    return results


def batch_analyze_dataset(video_dir, label_dir, output_file=None):
    """
    Analyze an entire dataset of videos and labels.
    
    Args:
        video_dir (str): Directory containing video files
        label_dir (str): Directory containing label files
        output_file (str): Optional output file for results
    """
    print(f"\nBatch Analysis")
    print("=" * 50)
    print(f"Video directory: {video_dir}")
    print(f"Label directory: {label_dir}")
    
    results = []
    issues = []
    
    # Find all video files
    video_extensions = ['.avi', '.mp4', '.mov', '.mkv']
    video_files = []
    
    for ext in video_extensions:
        video_files.extend(Path(video_dir).glob(f"*{ext}"))
    
    print(f"Found {len(video_files)} video files")
    
    for video_path in video_files:
        video_name = video_path.stem
        
        # Find corresponding label file
        label_path = None
        for label_file in Path(label_dir).glob(f"{video_name}.*"):
            if label_file.suffix == '.mat':
                label_path = label_file
                break
        
        if label_path is None:
            issue = f"No label file found for {video_path.name}"
            issues.append(issue)
            print(f"⚠️  {issue}")
            continue
        
        # Validate correspondence
        validation = validate_video_label_correspondence(str(video_path), str(label_path))
        results.append(validation)
        
        if 'error' in validation:
            issues.append(f"{video_path.name}: {validation['error']}")
        elif not validation['match']:
            issues.append(f"{video_path.name}: Frame count mismatch ({validation['difference']} frames)")
    
    # Summary
    print(f"\n📊 Dataset Analysis Summary")
    print("=" * 30)
    print(f"Total video files: {len(video_files)}")
    print(f"Successfully analyzed: {len(results)}")
    print(f"Issues found: {len(issues)}")
    
    if issues:
        print("\n🚨 Issues detected:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("\n✅ No issues detected!")
    
    # Save results if requested
    if output_file:
        import json
        with open(output_file, 'w') as f:
            json.dump({
                'summary': {
                    'total_videos': len(video_files),
                    'analyzed': len(results),
                    'issues': len(issues)
                },
                'results': results,
                'issues': issues
            }, f, indent=2)
        print(f"\nResults saved to: {output_file}")


def main():
    """Main function for command-line interface."""
    parser = argparse.ArgumentParser(description='Video Label Analysis Tool')
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Analyze single .mat file
    analyze_parser = subparsers.add_parser('analyze', help='Analyze a single .mat file')
    analyze_parser.add_argument('mat_file', help='Path to .mat file')
    analyze_parser.add_argument('--visualize', action='store_true', help='Create visualizations')
    
    # Validate video-label correspondence
    validate_parser = subparsers.add_parser('validate', help='Validate video-label correspondence')
    validate_parser.add_argument('video_file', help='Path to video file')
    validate_parser.add_argument('mat_file', help='Path to .mat file')
    
    # Batch analyze dataset
    batch_parser = subparsers.add_parser('batch', help='Batch analyze entire dataset')
    batch_parser.add_argument('video_dir', help='Directory containing video files')
    batch_parser.add_argument('label_dir', help='Directory containing label files')
    batch_parser.add_argument('--output', help='Output file for results (JSON)')
    
    args = parser.parse_args()
    
    if args.command == 'analyze':
        load_and_analyze_mat_file(args.mat_file, args.visualize)
    
    elif args.command == 'validate':
        validate_video_label_correspondence(args.video_file, args.mat_file)
    
    elif args.command == 'batch':
        batch_analyze_dataset(args.video_dir, args.label_dir, args.output)
    
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
