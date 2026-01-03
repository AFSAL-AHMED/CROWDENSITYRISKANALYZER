# Dataset Annotation Script
# This script classifies crowd images into LOW, MEDIUM, HIGH density categories

import os
import shutil
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm

# Paths
SOURCE_DIR = "../image dataset/archive/human detection dataset"
TARGET_DIR = "data/train"

# Create target directories
categories = ['low', 'medium', 'high']
for cat in categories:
    os.makedirs(os.path.join(TARGET_DIR, cat), exist_ok=True)

def analyze_crowd_density(image_path):
    # Analyzes image to determine crowd density level
    # Uses edge detection and pixel density analysis
    
    # Read image
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Edge detection (crowds have many edges)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges > 0) / edges.size
    
    # Dark pixel ratio (crowds tend to be darker)
    dark_pixels = np.sum(gray < 100) / gray.size
    
    # Calculate overall density score
    density_score = (edge_density * 0.7) + (dark_pixels * 0.3)
    
    # Classify based on thresholds
    if density_score < 0.15:
        return 'low'
    elif density_score < 0.30:
        return 'medium'
    else:
        return 'high'

def annotate_dataset():
    print("Starting Dataset Annotation...")
    print("Source:", SOURCE_DIR)
    print("Target:", TARGET_DIR)
    print()
    
    # Statistics
    stats = {'low': 0, 'medium': 0, 'high': 0, 'failed': 0}
    
    # Process both folders (0 and 1)
    for folder in ['0', '1']:
        folder_path = os.path.join(SOURCE_DIR, folder)
        if not os.path.exists(folder_path):
            continue
            
        images = list(Path(folder_path).glob('*.png')) + list(Path(folder_path).glob('*.jpg'))
        
        print("Processing folder", folder, "-", len(images), "images")
        
        for img_path in tqdm(images, desc="Folder " + folder):
            # Analyze density
            category = analyze_crowd_density(img_path)
            
            if category is None:
                stats['failed'] += 1
                continue
            
            # Copy to appropriate category folder
            dest_path = os.path.join(TARGET_DIR, category, img_path.name)
            shutil.copy2(str(img_path), dest_path)
            
            stats[category] += 1
    
    # Print results
    print()
    print("=" * 50)
    print("ANNOTATION COMPLETE")
    print("=" * 50)
    print("LOW density:   ", stats['low'], "images")
    print("MEDIUM density:", stats['medium'], "images")
    print("HIGH density:  ", stats['high'], "images")
    print("Failed:        ", stats['failed'], "images")
    print("TOTAL:         ", sum(stats.values()), "images")
    print("=" * 50)
    
    return stats

if __name__ == "__main__":
    try:
        stats = annotate_dataset()
        print()
        print("Dataset is ready for training!")
        print("Location:", os.path.abspath(TARGET_DIR))
    except Exception as e:
        print("Error:", e)
        import traceback
        traceback.print_exc()
