"""
Data preprocessing script for video anomaly detection.

This script helps preprocess video data and analyze labels.
"""

import argparse
import os
from src.data_processing import (
    extract_frames_from_video,
    get_video_info,
    resize_frames_in_directory,
    load_mat_labels,
    analyze_label_distribution,
    visualize_label_distribution,
    validate_labels_vs_video,
    check_label_consistency
)


def extract_frames_command(args):
    """Extract frames from videos."""
    if os.path.isfile(args.input):
        # Single video file
        video_name = os.path.splitext(os.path.basename(args.input))[0]
        output_dir = os.path.join(args.output, video_name)
        extract_frames_from_video(args.input, output_dir, args.interval)
    else:
        # Directory of videos
        for filename in os.listdir(args.input):
            if filename.lower().endswith(('.avi', '.mp4', '.mov', '.mkv')):
                video_path = os.path.join(args.input, filename)
                video_name = os.path.splitext(filename)[0]
                output_dir = os.path.join(args.output, video_name)
                extract_frames_from_video(video_path, output_dir, args.interval)


def analyze_labels_command(args):
    """Analyze label files."""
    if os.path.isfile(args.input):
        # Single label file
        labels = load_mat_labels(args.input)
        distribution = analyze_label_distribution(labels)
        print(f"Label distribution for {args.input}:")
        for label, stats in distribution.items():
            print(f"  {label}: {stats['count']} ({stats['percentage']:.1f}%)")
        
        if args.visualize:
            visualize_label_distribution(distribution)
    else:
        # Directory of label files
        all_labels = []
        for filename in os.listdir(args.input):
            if filename.endswith('.mat'):
                label_path = os.path.join(args.input, filename)
                try:
                    labels = load_mat_labels(label_path)
                    all_labels.extend(labels.flatten() if hasattr(labels, 'flatten') else [labels])
                except Exception as e:
                    print(f"Error loading {filename}: {e}")
        
        if all_labels:
            distribution = analyze_label_distribution(all_labels)
            print("Overall label distribution:")
            for label, stats in distribution.items():
                print(f"  {label}: {stats['count']} ({stats['percentage']:.1f}%)")
            
            if args.visualize:
                visualize_label_distribution(distribution)


def validate_dataset_command(args):
    """Validate dataset consistency."""
    inconsistencies = check_label_consistency(args.video_dir, args.label_dir)
    
    if inconsistencies:
        print(f"Found {len(inconsistencies)} inconsistencies:")
        for issue in inconsistencies:
            print(f"  - {issue}")
    else:
        print("Dataset validation passed - no inconsistencies found!")


def get_video_info_command(args):
    """Get information about video files."""
    if os.path.isfile(args.input):
        # Single video file
        info = get_video_info(args.input)
        print(f"Video: {args.input}")
        for key, value in info.items():
            print(f"  {key}: {value}")
    else:
        # Directory of videos
        for filename in os.listdir(args.input):
            if filename.lower().endswith(('.avi', '.mp4', '.mov', '.mkv')):
                video_path = os.path.join(args.input, filename)
                try:
                    info = get_video_info(video_path)
                    print(f"Video: {filename}")
                    for key, value in info.items():
                        print(f"  {key}: {value}")
                    print()
                except Exception as e:
                    print(f"Error processing {filename}: {e}")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Data preprocessing utilities')
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Extract frames command
    extract_parser = subparsers.add_parser('extract-frames', help='Extract frames from videos')
    extract_parser.add_argument('--input', type=str, required=True,
                               help='Input video file or directory')
    extract_parser.add_argument('--output', type=str, required=True,
                               help='Output directory for frames')
    extract_parser.add_argument('--interval', type=int, default=1,
                               help='Frame extraction interval')
    
    # Analyze labels command
    labels_parser = subparsers.add_parser('analyze-labels', help='Analyze label files')
    labels_parser.add_argument('--input', type=str, required=True,
                              help='Input label file or directory')
    labels_parser.add_argument('--visualize', action='store_true',
                              help='Create visualization plots')
    
    # Validate dataset command
    validate_parser = subparsers.add_parser('validate-dataset', help='Validate dataset consistency')
    validate_parser.add_argument('--video-dir', type=str, required=True,
                                help='Directory containing video files')
    validate_parser.add_argument('--label-dir', type=str, required=True,
                                help='Directory containing label files')
    
    # Video info command
    info_parser = subparsers.add_parser('video-info', help='Get video information')
    info_parser.add_argument('--input', type=str, required=True,
                            help='Input video file or directory')
    
    # Resize frames command
    resize_parser = subparsers.add_parser('resize-frames', help='Resize frame images')
    resize_parser.add_argument('--input', type=str, required=True,
                              help='Input directory containing frames')
    resize_parser.add_argument('--output', type=str, required=True,
                              help='Output directory for resized frames')
    resize_parser.add_argument('--width', type=int, default=224,
                              help='Target width')
    resize_parser.add_argument('--height', type=int, default=224,
                              help='Target height')
    
    args = parser.parse_args()
    
    if args.command == 'extract-frames':
        extract_frames_command(args)
    elif args.command == 'analyze-labels':
        analyze_labels_command(args)
    elif args.command == 'validate-dataset':
        validate_dataset_command(args)
    elif args.command == 'video-info':
        get_video_info_command(args)
    elif args.command == 'resize-frames':
        resize_frames_in_directory(args.input, args.output, (args.width, args.height))
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
