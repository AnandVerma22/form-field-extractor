"""
Image enhancement for better OCR accuracy
"""

import cv2
import numpy as np
from typing import Dict, Any


class ImageEnhancer:
    """Image enhancement utilities"""
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize image enhancer
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
    
    def enhance(self, image: np.ndarray) -> np.ndarray:
        """
        Apply all enhancements
        
        Args:
            image: Input image (BGR)
            
        Returns:
            Enhanced image
        """
        enhanced = image.copy()
        
        if self.config.get('denoise', True):
            enhanced = self.denoise(enhanced)
        
        if self.config.get('sharpen', True):
            enhanced = self.sharpen(enhanced)
        
        if self.config.get('contrast', True):
            enhanced = self.adjust_contrast(enhanced)
        
        return enhanced
    
    @staticmethod
    def denoise(image: np.ndarray) -> np.ndarray:
        """
        Remove noise from image
        
        Args:
            image: Input image
            
        Returns:
            Denoised image
        """
        # Use fastNlMeansDenoisingColored for color images
        return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
    
    @staticmethod
    def sharpen(image: np.ndarray) -> np.ndarray:
        """
        Sharpen image to enhance text
        
        Args:
            image: Input image
            
        Returns:
            Sharpened image
        """
        # Create sharpening kernel
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]])
        
        return cv2.filter2D(image, -1, kernel)
    
    @staticmethod
    def adjust_contrast(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
        """
        Adjust image contrast using CLAHE
        
        Args:
            image: Input image
            clip_limit: Contrast limit
            
        Returns:
            Contrast-adjusted image
        """
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        # Merge channels
        enhanced_lab = cv2.merge([l, a, b])
        
        # Convert back to BGR
        return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
    
    @staticmethod
    def adjust_brightness(image: np.ndarray, value: int = 0) -> np.ndarray:
        """
        Adjust brightness
        
        Args:
            image: Input image
            value: Brightness adjustment (-100 to 100)
            
        Returns:
            Brightness-adjusted image
        """
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        
        if value >= 0:
            lim = 255 - value
            v[v > lim] = 255
            v[v <= lim] += value
        else:
            lim = -value
            v[v < lim] = 0
            v[v >= lim] -= abs(value)
        
        enhanced_hsv = cv2.merge([h, s, v])
        return cv2.cvtColor(enhanced_hsv, cv2.COLOR_HSV2BGR)
    
    @staticmethod
    def binarize(image: np.ndarray, method: str = 'adaptive') -> np.ndarray:
        """
        Convert to binary (black and white)
        
        Args:
            image: Input image
            method: 'adaptive', 'otsu', or 'simple'
            
        Returns:
            Binary image
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        if method == 'adaptive':
            binary = cv2.adaptiveThreshold(
                gray, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                11, 2
            )
        elif method == 'otsu':
            _, binary = cv2.threshold(
                gray, 0, 255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
        else:  # simple
            _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        
        return binary
    
    @staticmethod
    def resize_to_max(
        image: np.ndarray,
        max_width: int = 2000,
        max_height: int = 3000
    ) -> np.ndarray:
        """
        Resize image while maintaining aspect ratio
        
        Args:
            image: Input image
            max_width: Maximum width
            max_height: Maximum height
            
        Returns:
            Resized image
        """
        height, width = image.shape[:2]
        
        # Calculate scale
        scale_w = max_width / width if width > max_width else 1.0
        scale_h = max_height / height if height > max_height else 1.0
        scale = min(scale_w, scale_h)
        
        if scale < 1.0:
            new_width = int(width * scale)
            new_height = int(height * scale)
            return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        
        return image