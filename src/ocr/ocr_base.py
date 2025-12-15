"""
Base OCR class - Interface for all OCR engines
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple
import numpy as np


class OCRResult:
    """OCR result for a single text region"""
    
    def __init__(
        self,
        text: str,
        confidence: float,
        bbox: List[List[int]],
        metadata: Dict[str, Any] = None
    ):
        """
        Initialize OCR result
        
        Args:
            text: Recognized text
            confidence: Confidence score (0-1)
            bbox: Bounding box [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            metadata: Additional metadata
        """
        self.text = text
        self.confidence = confidence
        self.bbox = bbox
        self.metadata = metadata or {}
    
    def get_bbox_points(self) -> List[Tuple[int, int]]:
        """Get bounding box as list of (x, y) tuples"""
        return [(int(point[0]), int(point[1])) for point in self.bbox]
    
    def get_center(self) -> Tuple[int, int]:
        """Get center point of bounding box"""
        points = self.get_bbox_points()
        center_x = sum(p[0] for p in points) // len(points)
        center_y = sum(p[1] for p in points) // len(points)
        return (center_x, center_y)
    
    def get_width_height(self) -> Tuple[int, int]:
        """Get width and height of bounding box"""
        points = self.get_bbox_points()
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        width = max(xs) - min(xs)
        height = max(ys) - min(ys)
        return (width, height)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary with all computed fields"""
        return {
            "text": self.text,
            "confidence": self.confidence,
            "bbox": self.bbox,
            "center": list(self.get_center()),  # Add center
            "width_height": list(self.get_width_height()),  # Add dimensions
            "metadata": self.metadata
        }
    
    def __repr__(self):
        return f"OCRResult(text='{self.text}', conf={self.confidence:.2f})"


class BaseOCR(ABC):
    """Base class for all OCR engines"""
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize OCR engine
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self.model = None
    
    @abstractmethod
    def load_model(self):
        """Load OCR model"""
        pass
    
    @abstractmethod
    def recognize(self, image: np.ndarray) -> List[OCRResult]:
        """
        Perform OCR on image
        
        Args:
            image: Input image as numpy array (BGR format)
            
        Returns:
            List of OCR results
        """
        pass
    
    def batch_recognize(self, images: List[np.ndarray]) -> List[List[OCRResult]]:
        """
        Perform OCR on multiple images
        
        Args:
            images: List of images
            
        Returns:
            List of OCR results for each image
        """
        results = []
        for image in images:
            results.append(self.recognize(image))
        return results
    
    def recognize_region(
        self,
        image: np.ndarray,
        bbox: List[List[int]]
    ) -> OCRResult:
        """
        Recognize text in specific region
        
        Args:
            image: Input image
            bbox: Bounding box [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            
        Returns:
            OCR result for the region
        """
        # Extract region
        points = np.array(bbox, dtype=np.int32)
        x_min = max(0, int(np.min(points[:, 0])))
        y_min = max(0, int(np.min(points[:, 1])))
        x_max = min(image.shape[1], int(np.max(points[:, 0])))
        y_max = min(image.shape[0], int(np.max(points[:, 1])))
        
        region = image[y_min:y_max, x_min:x_max]
        
        # Recognize
        results = self.recognize(region)
        
        # Return first result or empty
        if results:
            return results[0]
        else:
            return OCRResult(
                text="",
                confidence=0.0,
                bbox=bbox
            )
    
    def filter_by_confidence(
        self,
        results: List[OCRResult],
        threshold: float = 0.5
    ) -> List[OCRResult]:
        """
        Filter results by confidence threshold
        
        Args:
            results: OCR results
            threshold: Confidence threshold
            
        Returns:
            Filtered results
        """
        return [r for r in results if r.confidence >= threshold]
    
    def sort_by_position(
        self,
        results: List[OCRResult],
        direction: str = "top-to-bottom"
    ) -> List[OCRResult]:
        """
        Sort results by position
        
        Args:
            results: OCR results
            direction: 'top-to-bottom', 'left-to-right'
            
        Returns:
            Sorted results
        """
        if direction == "top-to-bottom":
            return sorted(results, key=lambda r: r.get_center()[1])
        elif direction == "left-to-right":
            return sorted(results, key=lambda r: r.get_center()[0])
        else:
            return results
    
    def get_full_text(
        self,
        results: List[OCRResult],
        separator: str = "\n"
    ) -> str:
        """
        Get concatenated text from all results
        
        Args:
            results: OCR results
            separator: Text separator
            
        Returns:
            Full text
        """
        return separator.join(r.text for r in results if r.text.strip())
    
    def __repr__(self):
        return f"{self.__class__.__name__}(config={self.config})"
