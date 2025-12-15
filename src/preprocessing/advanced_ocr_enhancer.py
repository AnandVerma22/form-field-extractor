"""
Advanced Image Enhancement for Maximum OCR Accuracy
Optimized for form field extraction
"""

import cv2
import numpy as np
from PIL import Image
import logging

logger = logging.getLogger(__name__)


class AdvancedOCREnhancer:
    """
    Advanced image enhancement for 85-90% OCR accuracy
    """
    
    def enhance_for_max_ocr(self, image: np.ndarray) -> np.ndarray:
        """
        Apply all enhancement techniques for maximum OCR accuracy
        
        Args:
            image: Input image
            
        Returns:
            Enhanced image optimized for OCR
        """
        
        logger.info("Applying advanced image enhancement...")
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # 1. Resolution Enhancement (3x upscale for small text)
        logger.info("  • Upscaling 3x for better resolution...")
        height, width = gray.shape
        gray = cv2.resize(
            gray,
            (width * 3, height * 3),
            interpolation=cv2.INTER_CUBIC
        )
        
        # 2. Noise Reduction
        logger.info("  • Removing noise...")
        gray = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
        
        # 3. Deskew (fix rotation) - FIXED VERSION
        logger.info("  • Correcting skew...")
        gray = self._deskew(gray)
        
        # 4. Contrast Enhancement (CLAHE)
        logger.info("  • Enhancing contrast...")
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        
        # 5. Sharpening
        logger.info("  • Sharpening text...")
        kernel = np.array([[-1,-1,-1],
                          [-1, 9,-1],
                          [-1,-1,-1]])
        gray = cv2.filter2D(gray, -1, kernel)
        
        # 6. Binarization (Otsu's method)
        logger.info("  • Binarizing image...")
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # 7. Morphological operations (clean up)
        logger.info("  • Cleaning up...")
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        # 8. Border padding (helps OCR at edges)
        binary = cv2.copyMakeBorder(
            binary, 50, 50, 50, 50,
            cv2.BORDER_CONSTANT,
            value=255
        )
        
        logger.info("✓ Enhancement complete!")
        return binary
    
    def _deskew(self, image: np.ndarray) -> np.ndarray:
        """Correct skew/rotation of the image - FIXED VERSION"""
        
        try:
            # Detect edges
            edges = cv2.Canny(image, 50, 150, apertureSize=3)
            
            # Detect lines using Hough Transform
            lines = cv2.HoughLines(edges, 1, np.pi/180, 200)
            
            if lines is None or len(lines) == 0:
                return image
            
            # Calculate average angle
            angles = []
            for line in lines[:10]:  # Use top 10 lines - FIXED
                rho, theta = line[0]  # FIXED: correct unpacking
                angle = (theta * 180 / np.pi) - 90
                angles.append(angle)
            
            if not angles:
                return image
            
            median_angle = np.median(angles)
            
            # Only rotate if angle is significant
            if abs(median_angle) < 0.5:
                return image
            
            # Rotate image
            (h, w) = image.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
            rotated = cv2.warpAffine(
                image, M, (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE
            )
            
            return rotated
            
        except Exception as e:
            logger.warning(f"Deskew failed: {e}, continuing without deskew")
            return image
