"""
Form Field Identifier
Analyzes ANY form and tells you what fields are present
"""

import re
from typing import List, Dict, Any
import numpy as np


class FormFieldIdentifier:
    """
    Identifies what fields/questions are present in any form
    """
    
    def __init__(self):
        # Common form field indicators
        self.field_indicators = [
            # Ends with colon or question mark
            r'([A-Za-z\s]{3,50})[\s]*[:\?]',
            
            # Common field patterns
            r'(?i)(name|date|address|phone|email|age|sex|gender|occupation)',
            r'(?i)(father|mother|guardian|spouse)',
            r'(?i)(signature|date of birth|place of birth)',
            r'(?i)(registration|certificate|card|number|id)',
        ]
    
    def identify_fields(self, ocr_results: List[Dict]) -> Dict[str, Any]:
        """
        Identify what fields are present in the form
        
        Args:
            ocr_results: OCR text regions
            
        Returns:
            Dictionary with identified fields
        """
        
        # Get all text
        all_text_regions = [r['text'] for r in ocr_results]
        
        # Find field labels
        field_labels = self._extract_field_labels(all_text_regions)
        
        # Categorize fields
        categorized = self._categorize_fields(field_labels)
        
        # Generate form description
        description = self._generate_form_description(categorized)
        
        return {
            "total_fields_identified": len(field_labels),
            "field_categories": categorized,
            "all_fields": field_labels,
            "form_description": description
        }
    
    def _extract_field_labels(self, text_regions: List[str]) -> List[str]:
        """Extract field labels from text"""
        
        labels = set()
        
        for text in text_regions:
            # Skip very short text
            if len(text.strip()) < 3:
                continue
            
            # Check if it's a label (ends with :, ?, or contains common field words)
            text_clean = text.strip()
            
            # Pattern 1: Text ending with : or ?
            if text_clean.endswith(':') or text_clean.endswith('?'):
                label = text_clean.rstrip(':?').strip()
                if 3 <= len(label) <= 50:
                    labels.add(label)
            
            # Pattern 2: Text containing field keywords
            text_lower = text_clean.lower()
            field_keywords = [
                'name', 'date', 'address', 'phone', 'mobile', 'email',
                'age', 'sex', 'gender', 'occupation', 'education',
                'father', 'mother', 'guardian', 'spouse',
                'signature', 'birth', 'place', 'city', 'state',
                'registration', 'certificate', 'number', 'id',
                'aadhar', 'pan', 'caste', 'religion',
            ]
            
            if any(kw in text_lower for kw in field_keywords):
                if len(text_clean) > 3 and len(text_clean) < 60:
                    labels.add(text_clean)
        
        return sorted(list(labels))
    
    def _categorize_fields(self, fields: List[str]) -> Dict[str, List[str]]:
        """Categorize fields into logical groups"""
        
        categories = {
            "Personal Information": [],
            "Parent/Guardian Details": [],
            "Contact Information": [],
            "Address": [],
            "Identification": [],
            "Dates": [],
            "Other": []
        }
        
        for field in fields:
            field_lower = field.lower()
            
            # Personal info
            if any(x in field_lower for x in ['name', 'age', 'sex', 'gender', 'occupation', 'education', 'religion', 'caste']):
                if any(x in field_lower for x in ['father', 'mother', 'guardian', 'parent']):
                    categories["Parent/Guardian Details"].append(field)
                else:
                    categories["Personal Information"].append(field)
            
            # Parent/Guardian
            elif any(x in field_lower for x in ['father', 'mother', 'guardian', 'parent', 'spouse']):
                categories["Parent/Guardian Details"].append(field)
            
            # Contact
            elif any(x in field_lower for x in ['phone', 'mobile', 'email', 'contact']):
                categories["Contact Information"].append(field)
            
            # Address
            elif any(x in field_lower for x in ['address', 'street', 'city', 'state', 'pincode', 'pin', 'locality', 'district']):
                categories["Address"].append(field)
            
            # IDs
            elif any(x in field_lower for x in ['number', 'id', 'aadhar', 'pan', 'registration', 'certificate']):
                categories["Identification"].append(field)
            
            # Dates
            elif any(x in field_lower for x in ['date', 'birth', 'issue', 'expiry', 'valid']):
                categories["Dates"].append(field)
            
            # Other
            else:
                categories["Other"].append(field)
        
        # Remove empty categories
        return {k: v for k, v in categories.items() if v}
    
    def _generate_form_description(self, categorized: Dict[str, List[str]]) -> str:
        """Generate human-readable description"""
        
        total_fields = sum(len(fields) for fields in categorized.values())
        
        description = f"This form has {total_fields} fields to fill:\n\n"
        
        for category, fields in categorized.items():
            if fields:
                description += f"{category}:\n"
                for field in fields:
                    description += f"  - {field}\n"
                description += "\n"
        
        return description
