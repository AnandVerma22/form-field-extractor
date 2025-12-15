"""
Generic Form Layout Analyzer
Analyzes ANY form structure without predefined templates
"""

import cv2
import numpy as np
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from collections import defaultdict


@dataclass
class FormElement:
    """Generic form element (label, field, checkbox, etc.)"""
    element_type: str  # 'label', 'field', 'checkbox', 'line', 'box'
    bbox: List[List[int]]
    text: str = ""
    confidence: float = 0.0
    properties: Dict = None
    
    def __post_init__(self):
        if self.properties is None:
            self.properties = {}
    
    def get_center(self) -> Tuple[int, int]:
        """Get center point"""
        xs = [p[0] for p in self.bbox]
        ys = [p[1] for p in self.bbox]
        return (sum(xs) // len(xs), sum(ys) // len(ys))
    
    def get_bounds(self) -> Tuple[int, int, int, int]:
        """Get bounding rectangle (x_min, y_min, x_max, y_max)"""
        xs = [p[0] for p in self.bbox]
        ys = [p[1] for p in self.bbox]
        return (min(xs), min(ys), max(xs), max(ys))


class GenericFormAnalyzer:
    """Analyzes form structure without predefined templates"""
    
    def __init__(self):
        self.elements = []
        self.key_value_pairs = []
        
    def analyze_form(self, image: np.ndarray, ocr_results: List[Dict]) -> Dict[str, Any]:
        """
        Analyze form structure and extract key-value pairs
        
        Args:
            image: Form image
            ocr_results: OCR results with bbox and text
            
        Returns:
            Dictionary with form structure and extracted data
        """
        # Detect form elements
        self._detect_visual_elements(image)
        self._classify_text_elements(ocr_results)
        
        # Extract key-value pairs using spatial relationships
        self._extract_key_value_pairs()
        
        # Detect checkboxes and their labels
        self._detect_checkboxes_with_labels(image)
        
        # Detect tables
        tables = self._detect_tables(image)
        
        return {
            "form_type": "generic",
            "elements": [self._element_to_dict(e) for e in self.elements],
            "key_value_pairs": self.key_value_pairs,
            "tables": tables,
            "statistics": {
                "num_labels": len([e for e in self.elements if e.element_type == 'label']),
                "num_fields": len([e for e in self.elements if e.element_type == 'field']),
                "num_checkboxes": len([e for e in self.elements if e.element_type == 'checkbox']),
                "num_key_value_pairs": len(self.key_value_pairs)
            }
        }
    
    def _detect_visual_elements(self, image: np.ndarray):
        """Detect visual form elements (lines, boxes, checkboxes)"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect horizontal and vertical lines
        h_lines = self._detect_lines(gray, horizontal=True)
        v_lines = self._detect_lines(gray, horizontal=False)
        
        # Detect boxes/rectangles (potential form fields)
        boxes = self._detect_boxes(gray)
        
        # Detect checkboxes (small squares)
        checkboxes = self._detect_checkboxes(gray)
        
        # Add to elements
        for line in h_lines:
            self.elements.append(FormElement(
                element_type='line',
                bbox=line,
                properties={'orientation': 'horizontal'}
            ))
        
        for line in v_lines:
            self.elements.append(FormElement(
                element_type='line',
                bbox=line,
                properties={'orientation': 'vertical'}
            ))
        
        for box in boxes:
            self.elements.append(FormElement(
                element_type='box',
                bbox=box,
                properties={'is_field': True}
            ))
        
        for checkbox in checkboxes:
            self.elements.append(FormElement(
                element_type='checkbox',
                bbox=checkbox,
                properties={'checked': bool(self._is_checkbox_filled(image, checkbox))}  # Convert to Python bool
            ))
    
    def _detect_lines(self, gray: np.ndarray, horizontal: bool = True) -> List[List[List[int]]]:
        """Detect horizontal or vertical lines"""
        lines = []
        
        # Create kernel for line detection
        if horizontal:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        else:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
        
        # Apply morphology
        detected = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel, iterations=2)
        
        # Find contours
        contours, _ = cv2.findContours(detected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            
            # Filter by size
            if horizontal and w > 50 and h < 10:
                lines.append([[x, y], [x+w, y], [x+w, y+h], [x, y+h]])
            elif not horizontal and h > 50 and w < 10:
                lines.append([[x, y], [x+w, y], [x+w, y+h], [x, y+h]])
        
        return lines
    
    def _detect_boxes(self, gray: np.ndarray) -> List[List[List[int]]]:
        """Detect rectangular boxes (potential form fields)"""
        boxes = []
        
        # Edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        for cnt in contours:
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(cnt)
            
            # Filter: reasonable size boxes
            if 20 < w < 500 and 10 < h < 100:
                # Check if it's rectangular enough
                area = cv2.contourArea(cnt)
                rect_area = w * h
                if area > 0 and rect_area / area < 1.5:  # Close to rectangular
                    boxes.append([[x, y], [x+w, y], [x+w, y+h], [x, y+h]])
        
        return boxes
    
    def _detect_checkboxes(self, gray: np.ndarray) -> List[List[List[int]]]:
        """Detect checkbox squares"""
        checkboxes = []
        
        # Edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            
            # Checkboxes are small squares
            if 10 < w < 40 and 10 < h < 40:
                # Check if square-ish
                aspect_ratio = w / float(h)
                if 0.7 < aspect_ratio < 1.3:
                    checkboxes.append([[x, y], [x+w, y], [x+w, y+h], [x, y+h]])
        
        return checkboxes
    
    def _is_checkbox_filled(self, image: np.ndarray, bbox: List[List[int]]) -> bool:
        """Check if checkbox is filled"""
        x_min = min(p[0] for p in bbox)
        y_min = min(p[1] for p in bbox)
        x_max = max(p[0] for p in bbox)
        y_max = max(p[1] for p in bbox)
        
        # Extract checkbox region
        region = image[y_min:y_max, x_min:x_max]
        
        if region.size == 0:
            return False
        
        # Convert to grayscale
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        
        # Check darkness (filled checkboxes are darker)
        mean_intensity = float(np.mean(gray))  # Convert to Python float
        
        return mean_intensity < 200  # Threshold for "filled"
    
    def _classify_text_elements(self, ocr_results: List[Dict]):
        """Classify OCR text as labels or field values"""
        
        for result in ocr_results:
            text = result['text'].strip()
            
            # Skip empty text
            if not text:
                continue
            
            # Heuristics to identify labels vs values
            is_label = (
                text.endswith(':') or
                text.endswith('?') or
                text.endswith('.') or
                len(text.split()) > 3  # Multi-word = likely label
            )
            
            element_type = 'label' if is_label else 'field'
            
            self.elements.append(FormElement(
                element_type=element_type,
                bbox=result['bbox'],
                text=text,
                confidence=float(result['confidence']),  # Ensure Python float
                properties={'ocr_source': True}
            ))
    
    def _extract_key_value_pairs(self):
        """Extract key-value pairs using spatial relationships"""
        
        labels = [e for e in self.elements if e.element_type == 'label' and e.text]
        fields = [e for e in self.elements if e.element_type == 'field' and e.text]
        
        for label in labels:
            # Find closest field to the right or below
            best_field = self._find_associated_field(label, fields)
            
            if best_field:
                self.key_value_pairs.append({
                    "key": label.text.rstrip(':?.'),
                    "value": best_field.text,
                    "confidence": float(min(label.confidence, best_field.confidence)),
                    "label_bbox": label.bbox,
                    "value_bbox": best_field.bbox
                })
    
    def _find_associated_field(
        self,
        label: FormElement,
        fields: List[FormElement]
    ) -> FormElement:
        """Find field associated with label using spatial proximity"""
        
        label_center = label.get_center()
        label_bounds = label.get_bounds()
        
        candidates = []
        
        for field in fields:
            field_center = field.get_center()
            field_bounds = field.get_bounds()
            
            # Check if field is to the right (same line)
            if abs(field_center[1] - label_center[1]) < 20:  # Same horizontal line
                if field_bounds[0] > label_bounds[2]:  # Field is to the right
                    distance = field_bounds[0] - label_bounds[2]
                    if distance < 300:  # Within reasonable distance
                        candidates.append((field, distance, 'horizontal'))
            
            # Check if field is below (next line)
            elif field_bounds[1] > label_bounds[3]:  # Field is below
                vertical_distance = field_bounds[1] - label_bounds[3]
                horizontal_distance = abs(field_center[0] - label_center[0])
                
                if vertical_distance < 50 and horizontal_distance < 100:
                    total_distance = vertical_distance + horizontal_distance * 0.5
                    candidates.append((field, total_distance, 'vertical'))
        
        # Return closest candidate
        if candidates:
            # Prefer horizontal alignment
            horizontal = [c for c in candidates if c[2] == 'horizontal']
            if horizontal:
                horizontal.sort(key=lambda x: x[1])
                return horizontal[0][0]
            else:
                candidates.sort(key=lambda x: x[1])
                return candidates[0][0]
        
        return None
    
    def _detect_checkboxes_with_labels(self, image: np.ndarray):
        """Match checkboxes with their labels"""
        
        checkboxes = [e for e in self.elements if e.element_type == 'checkbox']
        text_elements = [e for e in self.elements if e.text]
        
        for checkbox in checkboxes:
            # Find label near checkbox (usually to the right)
            label = self._find_checkbox_label(checkbox, text_elements)
            
            if label:
                self.key_value_pairs.append({
                    "key": label.text,
                    "value": "checked" if checkbox.properties.get('checked') else "unchecked",
                    "confidence": 1.0,
                    "element_type": "checkbox",
                    "label_bbox": label.bbox,
                    "value_bbox": checkbox.bbox
                })
    
    def _find_checkbox_label(
        self,
        checkbox: FormElement,
        text_elements: List[FormElement]
    ) -> FormElement:
        """Find label associated with checkbox"""
        
        checkbox_center = checkbox.get_center()
        checkbox_bounds = checkbox.get_bounds()
        
        candidates = []
        
        for text_elem in text_elements:
            text_center = text_elem.get_center()
            text_bounds = text_elem.get_bounds()
            
            # Check if text is to the right and on same line
            if abs(text_center[1] - checkbox_center[1]) < 20:
                if text_bounds[0] > checkbox_bounds[2]:
                    distance = text_bounds[0] - checkbox_bounds[2]
                    if distance < 200:
                        candidates.append((text_elem, distance))
        
        if candidates:
            candidates.sort(key=lambda x: x[1])
            return candidates[0][0]
        
        return None
    
    def _detect_tables(self, image: np.ndarray) -> List[Dict]:
        """Detect table structures in the form"""
        # Simplified table detection
        # In production, use models like Table Transformer
        
        tables = []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect grid patterns
        h_lines = self._detect_lines(gray, horizontal=True)
        v_lines = self._detect_lines(gray, horizontal=False)
        
        if len(h_lines) >= 3 and len(v_lines) >= 3:
            tables.append({
                "type": "grid_table",
                "num_rows": len(h_lines) - 1,
                "num_cols": len(v_lines) - 1,
                "confidence": 0.8
            })
        
        return tables
    
    def _element_to_dict(self, element: FormElement) -> Dict:
        """Convert element to dictionary with proper type conversion"""
        # Convert properties to JSON-serializable format
        properties = {}
        for key, value in element.properties.items():
            if isinstance(value, (np.bool_, np.integer, np.floating)):
                # Convert numpy types to Python types
                properties[key] = value.item()
            else:
                properties[key] = value
        
        return {
            "type": element.element_type,
            "bbox": element.bbox,
            "text": element.text,
            "confidence": float(element.confidence),
            "center": list(element.get_center()),
            "properties": properties
        }
