"""
Hybrid General Form Extractor
Combines: OCR + Layout Analysis + AI Understanding
Works with ANY form without templates!
"""

import numpy as np
from typing import Dict, List, Any, Optional
import json
import re
from PIL import Image


class HybridGeneralExtractor:
    """
    General form extractor that combines multiple approaches:
    1. OCR for text extraction
    2. Layout analysis for structure understanding
    3. Semantic analysis for field identification
    """
    
    def __init__(self):
        self.form_type_keywords = {
            "birth_certificate": ["birth", "born", "child", "mother", "father", "delivery"],
            "death_certificate": ["death", "deceased", "died", "cause of death"],
            "tax_form": ["tax", "income", "deduction", "irs", "gst", "income tax"],
            "application": ["application", "applicant", "apply"],
            "registration": ["registration", "register", "enrolled"],
            "medical": ["patient", "diagnosis", "treatment", "medical", "hospital"],
        }
        
        self.semantic_field_patterns = {
            # Names
            "full_name": ["name", "full name", "applicant name"],
            "child_name": ["child's name", "childs name", "name of child", "baby name"],
            "father_name": ["father's name", "fathers name", "name of father"],
            "mother_name": ["mother's name", "mothers name", "name of mother"],
            
            # Dates
            "date_of_birth": ["date of birth", "dob", "birth date", "born on"],
            "date_of_death": ["date of death", "died on", "death date"],
            "date": ["date", "dated"],
            
            # Places
            "place_of_birth": ["place of birth", "birth place", "born at"],
            "place_of_death": ["place of death", "died at"],
            "address": ["address", "residence", "residing at"],
            
            # Contact
            "mobile": ["mobile", "phone", "contact number", "telephone"],
            "email": ["email", "e-mail", "email id"],
            
            # IDs
            "aadhar": ["aadhar", "aadhaar", "aadhar no", "uid"],
            "registration_number": ["registration no", "reg no", "registration number"],
            
            # Demographics
            "sex": ["sex", "gender", "male/female"],
            "age": ["age", "years old"],
            "religion": ["religion"],
            "occupation": ["occupation", "profession", "work"],
            "education": ["education", "qualification", "education level"],
            
            # Medical
            "weight": ["weight", "birth weight", "wt"],
            "height": ["height", "ht"],
            "duration": ["duration", "weeks", "gestation"],
        }
    
    def extract_from_form(
        self,
        image: np.ndarray,
        ocr_results: List[Dict],
        layout_analysis: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Extract structured data from any form
        
        Args:
            image: Form image
            ocr_results: OCR results
            layout_analysis: Layout analysis results
            
        Returns:
            Structured extraction results
        """
        
        # Step 1: Identify form type
        form_type = self._identify_form_type(ocr_results)
        
        # Step 2: Extract all key-value pairs from layout analysis
        key_value_pairs = layout_analysis.get('key_value_pairs', [])
        
        # Step 3: Map to semantic fields
        semantic_fields = self._map_to_semantic_fields(key_value_pairs, form_type)
        
        # Step 4: Extract additional fields using pattern matching
        additional_fields = self._extract_additional_fields(ocr_results, semantic_fields)
        
        # Step 5: Merge results
        final_fields = {**semantic_fields, **additional_fields}
        
        # Step 6: Post-process and clean
        cleaned_fields = self._clean_fields(final_fields)
        
        return {
            "form_type": form_type,
            "extraction_method": "hybrid_general",
            "fields_extracted": len(cleaned_fields),
            "extracted_data": cleaned_fields,
            "raw_key_value_pairs": key_value_pairs[:10],  # First 10 for reference
            "metadata": {
                "total_ocr_regions": len(ocr_results),
                "total_key_value_pairs": len(key_value_pairs),
                "confidence": "high" if len(cleaned_fields) > 5 else "medium"
            }
        }
    
    def _identify_form_type(self, ocr_results: List[Dict]) -> str:
        """Identify form type from OCR text"""
        
        # Combine all OCR text
        all_text = " ".join([r.get('text', '').lower() for r in ocr_results])
        
        # Count keyword matches for each form type
        scores = {}
        for form_type, keywords in self.form_type_keywords.items():
            score = sum(1 for keyword in keywords if keyword in all_text)
            scores[form_type] = score
        
        # Return type with highest score
        if max(scores.values()) > 0:
            return max(scores, key=scores.get)
        
        return "general_form"
    
    def _map_to_semantic_fields(
        self,
        key_value_pairs: List[Dict],
        form_type: str
    ) -> Dict[str, str]:
        """Map detected key-value pairs to semantic field names"""
        
        semantic_fields = {}
        
        for pair in key_value_pairs:
            key = pair.get('key', '').lower()
            value = pair.get('value', '')
            
            # Skip empty or very low confidence
            if not value or pair.get('confidence', 0) < 0.1:
                continue
            
            # Match key to semantic field
            matched_field = self._match_key_to_field(key)
            
            if matched_field:
                # If field already exists, keep higher confidence value
                if matched_field in semantic_fields:
                    existing_conf = semantic_fields.get(f"{matched_field}_confidence", 0)
                    new_conf = pair.get('confidence', 0)
                    if new_conf > existing_conf:
                        semantic_fields[matched_field] = value
                        semantic_fields[f"{matched_field}_confidence"] = new_conf
                else:
                    semantic_fields[matched_field] = value
                    semantic_fields[f"{matched_field}_confidence"] = pair.get('confidence', 0)
        
        # Remove confidence scores from final output
        return {k: v for k, v in semantic_fields.items() if not k.endswith('_confidence')}
    
    def _match_key_to_field(self, key: str) -> Optional[str]:
        """Match a key string to a semantic field name"""
        
        key_lower = key.lower().strip()
        
        for field_name, patterns in self.semantic_field_patterns.items():
            for pattern in patterns:
                # Fuzzy matching
                if pattern in key_lower or key_lower in pattern:
                    return field_name
                
                # Remove punctuation and check again
                key_clean = re.sub(r'[^\w\s]', '', key_lower)
                pattern_clean = re.sub(r'[^\w\s]', '', pattern)
                
                if pattern_clean in key_clean:
                    return field_name
        
        return None
    
    def _extract_additional_fields(
        self,
        ocr_results: List[Dict],
        existing_fields: Dict[str, str]
    ) -> Dict[str, str]:
        """Extract additional fields using pattern matching on raw OCR"""
        
        additional = {}
        all_text = " ".join([r.get('text', '') for r in ocr_results])
        
        # Extract dates if not already found
        if 'date_of_birth' not in existing_fields and 'date' not in existing_fields:
            dates = re.findall(r'\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b', all_text)
            if dates:
                additional['date_found'] = dates[0]
        
        # Extract phone numbers
        if 'mobile' not in existing_fields:
            phones = re.findall(r'\b\d{10}\b', all_text)
            if phones:
                additional['mobile_found'] = phones[0]
        
        # Extract emails
        if 'email' not in existing_fields:
            emails = re.findall(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', all_text)
            if emails:
                additional['email_found'] = emails[0]
        
        # Extract numbers (could be registration numbers, PIN codes, etc.)
        numbers = re.findall(r'\b\d{6,12}\b', all_text)
        if numbers and 'registration_number' not in existing_fields:
            additional['id_number_found'] = numbers[0]
        
        return additional
    
    def _clean_fields(self, fields: Dict[str, str]) -> Dict[str, str]:
        """Clean and standardize field values"""
        
        cleaned = {}
        
        for field_name, value in fields.items():
            if not value:
                continue
            
            # Clean value
            cleaned_value = value.strip()
            
            # Remove extra whitespace
            cleaned_value = " ".join(cleaned_value.split())
            
            # Field-specific cleaning
            if 'date' in field_name.lower():
                # Standardize date format
                cleaned_value = re.sub(r'[\\]', '/', cleaned_value)
            
            elif 'name' in field_name.lower():
                # Title case for names (if all lowercase or uppercase)
                if cleaned_value.islower() or cleaned_value.isupper():
                    cleaned_value = cleaned_value.title()
            
            elif 'email' in field_name.lower():
                # Lowercase emails
                cleaned_value = cleaned_value.lower()
            
            elif 'mobile' in field_name.lower() or 'phone' in field_name.lower():
                # Remove non-digits from phone
                cleaned_value = re.sub(r'\D', '', cleaned_value)
            
            # Only include if not too short and not gibberish
            if len(cleaned_value) >= 1 and not self._is_gibberish(cleaned_value):
                cleaned[field_name] = cleaned_value
        
        return cleaned
    
    def _is_gibberish(self, text: str) -> bool:
        """Check if text is likely gibberish"""
        
        if len(text) < 2:
            return True
        
        # Check ratio of vowels to consonants
        vowels = sum(1 for c in text.lower() if c in 'aeiou')
        consonants = sum(1 for c in text.lower() if c.isalpha() and c not in 'aeiou')
        
        if consonants == 0:
            return True
        
        # If more than 80% consonants, likely gibberish
        if vowels / (vowels + consonants) < 0.2:
            return True
        
        return False


class SmartFormExtractor:
    """
    Smart wrapper that uses best available method
    """
    
    def __init__(self):
        self.hybrid_extractor = HybridGeneralExtractor()
    
    def extract(
        self,
        image: np.ndarray,
        ocr_results: List[Dict],
        layout_analysis: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Extract using best available method
        
        Priority:
        1. VLM (if available)
        2. Hybrid (OCR + Layout + Semantic)
        3. Basic OCR
        """
        
        # Try VLM first
        try:
            from .vlm_form_extractor import VLMFormExtractor
            vlm = VLMFormExtractor()
            if vlm.model is not None:
                return vlm.extract_form_data(image)
        except:
            pass
        
        # Use hybrid approach
        return self.hybrid_extractor.extract_from_form(
            image,
            ocr_results,
            layout_analysis
        )
