"""
Intelligent field extractor for forms
Maps OCR results to structured form fields
"""

import re
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass


@dataclass
class FormField:
    """Represents an extracted form field"""
    field_name: str
    field_value: str
    confidence: float
    label_bbox: List[List[int]] = None
    value_bbox: List[List[int]] = None


class FieldExtractor:
    """Extract structured fields from OCR results"""
    
    def __init__(self):
        # Define field patterns for birth certificate
        self.field_patterns = {
            "date_of_birth": [
                r"date\s+of\s+birth",
                r"dob",
                r"birth\s+date"
            ],
            "child_name": [
                r"child'?s?\s+name",
                r"name\s+of\s+child"
            ],
            "sex": [
                r"sex",
                r"gender",
                r"male.*female"
            ],
            "father_name": [
                r"father'?s?\s+name",
                r"name\s+of\s+father"
            ],
            "mother_name": [
                r"mother'?s?\s+name",
                r"name\s+of\s+mother"
            ],
            "place_of_birth": [
                r"place\s+of\s+birth",
                r"birth\s+place"
            ],
            "religion_father": [
                r"religion\s+of\s+father"
            ],
            "religion_mother": [
                r"religion\s+of\s+mother"
            ],
            "father_education": [
                r"father'?s?\s+level\s+of\s+education",
                r"father.*education"
            ],
            "mother_education": [
                r"mother'?s?\s+level\s+of\s+education",
                r"mother.*education"
            ],
            "father_occupation": [
                r"father'?s?\s+occupation"
            ],
            "mother_occupation": [
                r"mother'?s?\s+occupation"
            ],
            "registration_number": [
                r"registration\s+no",
                r"reg.*no"
            ]
        }
    
    def extract_fields(self, ocr_results: List[Dict]) -> Dict[str, FormField]:
        """
        Extract structured fields from OCR results
        
        Args:
            ocr_results: List of OCR result dictionaries
            
        Returns:
            Dictionary of extracted fields
        """
        extracted_fields = {}
        
        # Sort regions by position (top to bottom, left to right)
        sorted_regions = sorted(
            ocr_results,
            key=lambda r: (r['center'][1], r['center'][0])
        )
        
        for field_name, patterns in self.field_patterns.items():
            field = self._find_field_value(field_name, patterns, sorted_regions)
            if field:
                extracted_fields[field_name] = field
        
        return extracted_fields
    
    def _find_field_value(
        self,
        field_name: str,
        patterns: List[str],
        regions: List[Dict]
    ) -> Optional[FormField]:
        """
        Find value for a specific field
        
        Args:
            field_name: Name of the field
            patterns: List of regex patterns to match the label
            regions: Sorted OCR regions
            
        Returns:
            FormField if found, None otherwise
        """
        # Find label region
        label_region = None
        label_index = None
        
        for idx, region in enumerate(regions):
            text = region['text'].lower()
            for pattern in patterns:
                if re.search(pattern, text, re.IGNORECASE):
                    label_region = region
                    label_index = idx
                    break
            if label_region:
                break
        
        if not label_region:
            return None
        
        # Find value region (nearby text)
        value_region = self._find_nearby_value(
            label_region,
            label_index,
            regions
        )
        
        if not value_region:
            return None
        
        return FormField(
            field_name=field_name,
            field_value=value_region['text'],
            confidence=value_region['confidence'],
            label_bbox=label_region['bbox'],
            value_bbox=value_region['bbox']
        )
    
    def _find_nearby_value(
        self,
        label_region: Dict,
        label_index: int,
        regions: List[Dict],
        max_distance: int = 200
    ) -> Optional[Dict]:
        """
        Find value near a label
        
        Args:
            label_region: The label region
            label_index: Index of label in regions list
            regions: All regions
            max_distance: Maximum distance in pixels
            
        Returns:
            Value region if found
        """
        label_center = label_region['center']
        label_y = label_center[1]
        label_right = label_region['bbox'][1][0]  # Right edge of label
        
        candidates = []
        
        # Look at regions after the label
        for region in regions[label_index + 1:label_index + 10]:
            region_center = region['center']
            region_y = region_center[1]
            region_left = region['bbox'][0][0]  # Left edge
            
            # Check if on same line (within 15 pixels vertically)
            if abs(region_y - label_y) < 15:
                # Check if to the right
                if region_left > label_right:
                    distance = region_left - label_right
                    if distance < max_distance:
                        # Filter out likely labels (contains colon or ends with question mark)
                        text = region['text']
                        if not (text.endswith(':') or text.endswith('?') or len(text) < 2):
                            candidates.append((region, distance))
        
        # Return closest candidate
        if candidates:
            candidates.sort(key=lambda x: x[1])
            return candidates[0][0]
        
        return None
    
    def to_dict(self, fields: Dict[str, FormField]) -> Dict[str, Any]:
        """Convert fields to dictionary"""
        result = {}
        for field_name, field in fields.items():
            result[field_name] = {
                "value": field.field_value,
                "confidence": field.confidence
            }
        return result
