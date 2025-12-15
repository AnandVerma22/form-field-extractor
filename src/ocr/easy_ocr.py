"""
EasyOCR implementation - Easy-to-use multilingual OCR
"""

import numpy as np
from typing import List, Dict, Any
import easyocr
from .ocr_base import BaseOCR, OCRResult


class EasyOCR(BaseOCR):
    """EasyOCR implementation"""
    
    def __init__(self, config: Dict[str, Any] = None):
        """Initialize EasyOCR"""
        super().__init__(config)
        
        self.lang_list = self.config.get('lang_list', ['en'])
        self.gpu = self.config.get('gpu', False)
        
        self.load_model()
    
    def load_model(self):
        """Load EasyOCR model"""
        try:
            self.model = easyocr.Reader(
                self.lang_list,
                gpu=self.gpu,
                verbose=False
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load EasyOCR model: {e}")
    
    def recognize(self, image: np.ndarray) -> List[OCRResult]:
        """Perform OCR on image using EasyOCR"""
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        # Perform OCR
        results = self.model.readtext(image)
        
        # Parse results
        ocr_results = []
        
        for result in results:
            try:
                bbox = result[0]  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                text = result[1]
                confidence = float(result[2])
                
                # Convert to list of lists
                bbox_list = [[int(point[0]), int(point[1])] for point in bbox]
                
                ocr_result = OCRResult(
                    text=text,
                    confidence=confidence,
                    bbox=bbox_list,
                    metadata={
                        'engine': 'easyocr',
                        'languages': self.lang_list
                    }
                )
                
                ocr_results.append(ocr_result)
                
            except Exception as e:
                continue
        
        return ocr_results
