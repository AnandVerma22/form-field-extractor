"""
PaddleOCR implementation - Fast and accurate OCR engine
"""

import numpy as np
from typing import List, Dict, Any
from paddleocr import PaddleOCR as PaddleOCREngine
from .ocr_base import BaseOCR, OCRResult


class PaddleOCR(BaseOCR):
    """PaddleOCR implementation"""
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize PaddleOCR
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        
        # Default configuration
        self.lang = self.config.get('lang', 'en')
        self.use_angle_cls = self.config.get('use_angle_cls', True)
        self.use_gpu = self.config.get('use_gpu', False)
        self.det_db_thresh = self.config.get('det_db_thresh', 0.3)
        self.det_db_box_thresh = self.config.get('det_db_box_thresh', 0.5)
        self.rec_batch_num = self.config.get('rec_batch_num', 6)
        
        # Load model
        self.load_model()
    
    def load_model(self):
        """Load PaddleOCR model"""
        try:
            self.model = PaddleOCREngine(
                use_angle_cls=self.use_angle_cls,
                lang=self.lang,
                use_gpu=self.use_gpu,
                det_db_thresh=self.det_db_thresh,
                det_db_box_thresh=self.det_db_box_thresh,
                rec_batch_num=self.rec_batch_num
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load PaddleOCR model: {e}")
    
    def recognize(self, image: np.ndarray) -> List[OCRResult]:
        """
        Perform OCR on image using PaddleOCR
        
        Args:
            image: Input image as numpy array (BGR format)
            
        Returns:
            List of OCR results
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Perform OCR
        result = self.model.ocr(image, cls=self.use_angle_cls)
        
        # Parse results
        ocr_results = []
        
        if result is None or len(result) == 0:
            return ocr_results
        
        # PaddleOCR returns list of lists (for multiple images)
        # We process single image, so take first element
        if isinstance(result[0], list):
            result = result[0]
        
        if result is None:
            return ocr_results
        
        for line in result:
            try:
                # Extract bbox and text info
                bbox = line[0]
                text_info = line[1]
                
                text = text_info[0]
                confidence = float(text_info[1])
                
                # Convert bbox to list of lists
                bbox_list = [[int(point[0]), int(point[1])] for point in bbox]
                
                # Create OCR result
                ocr_result = OCRResult(
                    text=text,
                    confidence=confidence,
                    bbox=bbox_list,
                    metadata={
                        'engine': 'paddleocr',
                        'language': self.lang
                    }
                )
                
                ocr_results.append(ocr_result)
                
            except Exception as e:
                continue
        
        return ocr_results
