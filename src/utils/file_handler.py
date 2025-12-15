"""
File handling utilities
"""

import cv2
import numpy as np
import json
from pathlib import Path
from typing import Any, Dict
import logging

logger = logging.getLogger(__name__)


class FileHandler:
    """Handle file operations for images and data"""
    
    def load_image(self, path: str) -> np.ndarray:
        """
        Load an image from file
        
        Args:
            path: Path to image file
            
        Returns:
            Image as numpy array (BGR format)
        """
        image = cv2.imread(str(path))
        
        if image is None:
            raise ValueError(f"Failed to load image: {path}")
        
        return image
    
    def save_image(self, image: np.ndarray, path: str) -> None:
        """
        Save an image to file
        
        Args:
            image: Image as numpy array
            path: Path to save to
        """
        try:
            # Ensure directory exists
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            
            # Handle both grayscale and color images
            if len(image.shape) == 2:
                # Grayscale image - save directly
                cv2.imwrite(str(path), image)
            else:
                # Color image - convert BGR to RGB for saving
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                cv2.imwrite(str(path), image_rgb)
            
            logger.debug(f"Saved image: {path}")
            
        except Exception as e:
            logger.error(f"Failed to save image to {path}: {e}")
            raise
    
    def save_json(self, data: Any, path: str, indent: int = 2) -> None:
        """
        Save data as JSON
        
        Args:
            data: Data to save
            path: Path to save to
            indent: JSON indentation
        """
        try:
            # Ensure directory exists
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=indent, ensure_ascii=False)
            
            logger.debug(f"Saved JSON: {path}")
            
        except Exception as e:
            logger.error(f"Failed to save JSON to {path}: {e}")
            raise
    
    def load_json(self, path: str) -> Any:
        """
        Load data from JSON
        
        Args:
            path: Path to JSON file
            
        Returns:
            Loaded data
        """
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load JSON from {path}: {e}")
            raise
    
    def ensure_directory(self, path: Path) -> None:
        """
        Ensure a directory exists
        
        Args:
            path: Directory path
        """
        Path(path).mkdir(parents=True, exist_ok=True)
