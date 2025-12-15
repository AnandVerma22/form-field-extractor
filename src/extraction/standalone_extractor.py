"""
Standalone Universal Document Extractor
Works with ANY document - completely independent system
"""

import json
import re
from typing import Dict, List, Any
import numpy as np


class UniversalDocumentExtractor:
    """
    Standalone document extractor
    No dependencies on external systems
    """
    
    def __init__(self, llm_provider: str = "local"):
        """
        Initialize extractor
        
        Args:
            llm_provider: "local" (rule-based) or "api" (OpenAI/Claude)
        """
        self.llm_provider = llm_provider
        
    def extract(self, image: np.ndarray, ocr_text: str) -> Dict[str, Any]:
        """
        Extract structured data from any document
        
        Args:
            image: Document image
            ocr_text: OCR-extracted text
            
        Returns:
            Structured data
        """
        
        # Step 1: Detect document type
        doc_type = self._detect_document_type(ocr_text)
        
        # Step 2: Extract all potential fields
        fields = self._extract_all_fields(ocr_text)
        
        # Step 3: Categorize fields by type
        categorized = self._categorize_fields(fields, doc_type)
        
        return {
            "document_type": doc_type,
            "extracted_data": categorized,
            "raw_fields": fields[:20],  # Sample for debugging
            "total_fields_found": len(fields)
        }
    
    def _detect_document_type(self, text: str) -> str:
        """Detect document type from keywords"""
        
        text_lower = text.lower()
        
        # Document signatures
        signatures = {
            "ration_card": ["ration card", "food", "grain", "ration"],
            "pan_card": ["income tax", "permanent account", "pan"],
            "aadhar_card": ["aadhaar", "aadhar", "uidai"],
            "caste_certificate": ["caste certificate", "sc/st", "obc"],
            "driving_license": ["driving license", "licence", "vehicle"],
            "passport": ["passport", "republic of india", "travel"],
            "voter_id": ["voter", "election", "electoral"],
            "birth_certificate": ["birth certificate", "born", "date of birth"],
            "death_certificate": ["death certificate", "deceased", "died"],
            "bank_statement": ["bank", "account statement", "transaction"],
            "salary_slip": ["salary", "pay slip", "earnings"],
            "job_application": ["application for", "post of", "position"],
        }
        
        scores = {}
        for doc_type, keywords in signatures.items():
            score = sum(1 for kw in keywords if kw in text_lower)
            if score > 0:
                scores[doc_type] = score
        
        return max(scores, key=scores.get) if scores else "unknown_document"
    
    def _extract_all_fields(self, text: str) -> List[Dict[str, str]]:
        """Extract all potential fields using multiple strategies"""
        
        fields = []
        
        # Strategy 1: Key-value patterns (Label: Value)
        kv_pattern = r'([A-Za-z\s]{3,30})\s*[:]\s*([^\n]{1,100})'
        matches = re.findall(kv_pattern, text)
        for key, value in matches:
            if value.strip():
                fields.append({
                    "key": key.strip(),
                    "value": value.strip(),
                    "type": "labeled"
                })
        
        # Strategy 2: Structured IDs
        id_patterns = {
            "pan": r'\b[A-Z]{5}\d{4}[A-Z]\b',
            "aadhar": r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b',
            "mobile": r'\b[6-9]\d{9}\b',
            "email": r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            "pincode": r'\b\d{6}\b',
            "date": r'\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b',
        }
        
        for field_type, pattern in id_patterns.items():
            matches = re.findall(pattern, text)
            for match in matches:
                fields.append({
                    "key": field_type,
                    "value": match,
                    "type": "pattern"
                })
        
        # Strategy 3: Named entities (Names after specific labels)
        name_contexts = [
            r'(?i)name\s*:?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})',
            r'(?i)father[\'s]?\s+name\s*:?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})',
            r'(?i)mother[\'s]?\s+name\s*:?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})',
        ]
        
        for pattern in name_contexts:
            matches = re.findall(pattern, text)
            for match in matches:
                fields.append({
                    "key": "name",
                    "value": match,
                    "type": "entity"
                })
        
        return fields
    
    def _categorize_fields(self, fields: List[Dict], doc_type: str) -> Dict[str, Any]:
        """Organize fields into meaningful categories"""
        
        categorized = {
            "personal_info": {},
            "identification": {},
            "contact": {},
            "address": {},
            "dates": {},
            "other": {}
        }
        
        for field in fields:
            key = field['key'].lower()
            value = field['value']
            
            # Categorize
            if any(x in key for x in ['name', 'father', 'mother', 'gender', 'sex']):
                categorized['personal_info'][field['key']] = value
            
            elif any(x in key for x in ['pan', 'aadhar', 'id', 'number', 'card']):
                categorized['identification'][field['key']] = value
            
            elif any(x in key for x in ['mobile', 'phone', 'email']):
                categorized['contact'][field['key']] = value
            
            elif any(x in key for x in ['address', 'pincode', 'city', 'state']):
                categorized['address'][field['key']] = value
            
            elif any(x in key for x in ['date', 'birth', 'issue', 'expiry']):
                categorized['dates'][field['key']] = value
            
            else:
                categorized['other'][field['key']] = value
        
        # Remove empty categories
        return {k: v for k, v in categorized.items() if v}
