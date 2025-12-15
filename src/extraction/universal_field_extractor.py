"""
Universal Field Extractor
Extracts what fields/details ANY form is asking for
NO form type classification - just field detection
"""

from difflib import SequenceMatcher
from typing import List, Dict, Any
import re


class UniversalFieldExtractor:
    """
    Extracts fields from ANY form without knowing form type
    """
    
    def __init__(self):
        # Common field patterns (NOT form-specific)
        self.common_field_names = [
            # Names
            "Name", "Full Name", "First Name", "Last Name", "Middle Name",
            "Father's Name", "Mother's Name", "Spouse Name", "Guardian Name",
            "Child's Name", "Applicant Name", "Employee Name",
            
            # Dates
            "Date", "Date of Birth", "DOB", "Birth Date",
            "Issue Date", "Expiry Date", "Valid Until", "From Date", "To Date",
            
            # Gender/Age
            "Sex", "Gender", "Male/Female", "Age",
            
            # Contact
            "Mobile", "Mobile No", "Mobile Number", "Phone", "Phone Number",
            "Email", "Email ID", "Email Address", "Contact Number",
            
            # Address
            "Address", "Permanent Address", "Current Address", "Residential Address",
            "House No", "House Number", "Street", "Locality", "Area",
            "Town", "Village", "Town or Village", "City",
            "District", "Sub-District", "Tehsil",
            "State", "Union Territory", "State or Union Territory",
            "PIN Code", "Pincode", "Postal Code", "ZIP Code",
            "Ward Number", "Block", "Sector",
            
            # IDs
            "Aadhar", "Aadhar No", "Aadhar Number", "UID",
            "PAN", "PAN Number", "PAN Card",
            "Voter ID", "Election ID", "EPIC Number",
            "Passport Number", "License Number", "Registration Number",
            "Certificate Number", "Application Number", "Reference Number",
            
            # Family
            "Number of Members", "Family Members", "Dependents",
            "Relationship", "Marital Status",
            
            # Education/Work
            "Education", "Qualification", "Educational Qualification",
            "Occupation", "Profession", "Employment", "Designation",
            "Company Name", "Organization", "Employer",
            "Experience", "Years of Experience",
            
            # Financial
            "Income", "Annual Income", "Monthly Income", "Salary",
            "Account Number", "Bank Name", "IFSC Code", "Branch",
            
            # Religion/Caste/Category
            "Religion", "Caste", "Category", "SC/ST/OBC",
            "Nationality", "Citizenship",
            
            # Medical
            "Blood Group", "Height", "Weight", "Medical Condition",
            
            # Other Common
            "Signature", "Declaration", "Photo", "Photograph",
            "Place", "Remarks", "Purpose", "Reason",
            "Hospital Name", "Institution Name", "School Name",
        ]
    
    def extract_fields(self, ocr_results: List[Dict]) -> Dict[str, Any]:
        """
        Extract what fields the form is asking for
        
        Args:
            ocr_results: OCR text regions
            
        Returns:
            Organized list of fields
        """
        
        # Extract all potential field labels
        detected_labels = self._detect_field_labels(ocr_results)
        
        # Correct OCR errors
        corrected_labels = self._correct_field_names(detected_labels)
        
        # Remove duplicates and organize
        unique_fields = self._organize_fields(corrected_labels)
        
        return {
            "total_fields": len(unique_fields),
            "fields_by_category": unique_fields,
            "field_list": self._flatten_fields(unique_fields)
        }
    
    def _detect_field_labels(self, ocr_results: List[Dict]) -> List[str]:
        """Detect potential field labels from OCR"""
        
        labels = []
        
        for result in ocr_results:
            text = result.get('text', '').strip()
            
            if len(text) < 3:
                continue
            
            # Pattern 1: Text ending with colon
            if text.endswith(':'):
                label = text[:-1].strip()
                if 3 <= len(label) <= 60:
                    labels.append(label)
            
            # Pattern 2: Text ending with question mark
            elif text.endswith('?'):
                label = text[:-1].strip()
                if 3 <= len(label) <= 60:
                    labels.append(label)
            
            # Pattern 3: Text in parentheses like "(if available)"
            elif '(' in text and ')' in text:
                # Extract text before parentheses
                before_paren = text.split('(')[0].strip()
                if 3 <= len(before_paren) <= 60:
                    labels.append(before_paren)
            
            # Pattern 4: Multi-word text that looks like a label
            elif len(text.split()) >= 2 and len(text) <= 50:
                # Check if it contains field-related keywords
                text_lower = text.lower()
                if any(kw in text_lower for kw in [
                    'name', 'number', 'no', 'date', 'address', 'mobile',
                    'email', 'age', 'sex', 'gender', 'father', 'mother',
                    'occupation', 'education', 'place', 'district', 'state'
                ]):
                    labels.append(text)
        
        return labels
    
    def _correct_field_names(self, detected: List[str]) -> List[str]:
        """Correct OCR errors using fuzzy matching"""
        
        corrected = []
        
        for text in detected:
            # Clean text
            cleaned = re.sub(r'[^\w\s\'-/()]', '', text).strip()
            
            if len(cleaned) < 3:
                continue
            
            # Find best match from known fields
            best_match = self._find_best_match(cleaned)
            corrected.append(best_match)
        
        return corrected
    
    def _find_best_match(self, text: str) -> str:
        """Find best matching known field name"""
        
        text_lower = text.lower()
        best_match = text
        best_score = 0
        
        for known_field in self.common_field_names:
            score = SequenceMatcher(None, text_lower, known_field.lower()).ratio()
            
            if score > best_score:
                best_score = score
                best_match = known_field
        
        # If similarity too low, keep original
        if best_score < 0.5:
            return text
        
        return best_match
    
    def _organize_fields(self, fields: List[str]) -> Dict[str, List[str]]:
        """Organize fields into logical categories"""
        
        categories = {
            "Personal Details": [],
            "Contact Information": [],
            "Address": [],
            "Identification": [],
            "Family/Parent Details": [],
            "Education & Employment": [],
            "Dates": [],
            "Other": []
        }
        
        # Remove duplicates
        unique_fields = list(set(fields))
        
        for field in unique_fields:
            field_lower = field.lower()
            added = False
            
            # Personal Details
            if any(x in field_lower for x in [
                'name', 'age', 'sex', 'gender', 'blood', 'height', 'weight'
            ]) and not any(x in field_lower for x in ['father', 'mother', 'parent', 'guardian']):
                categories["Personal Details"].append(field)
                added = True
            
            # Contact
            if any(x in field_lower for x in ['mobile', 'phone', 'email', 'contact']):
                categories["Contact Information"].append(field)
                added = True
            
            # Address
            if any(x in field_lower for x in [
                'address', 'house', 'street', 'locality', 'town', 'village',
                'city', 'district', 'state', 'pin', 'ward', 'block'
            ]):
                categories["Address"].append(field)
                added = True
            
            # IDs
            if any(x in field_lower for x in [
                'aadhar', 'pan', 'voter', 'passport', 'license',
                'certificate', 'registration', 'application', 'number', 'id'
            ]) and 'phone' not in field_lower and 'mobile' not in field_lower:
                categories["Identification"].append(field)
                added = True
            
            # Family
            if any(x in field_lower for x in [
                'father', 'mother', 'parent', 'guardian', 'spouse',
                'family', 'child', 'dependent', 'relationship'
            ]):
                categories["Family/Parent Details"].append(field)
                added = True
            
            # Education/Work
            if any(x in field_lower for x in [
                'education', 'qualification', 'occupation', 'profession',
                'employment', 'company', 'organization', 'experience',
                'designation', 'salary', 'income'
            ]):
                categories["Education & Employment"].append(field)
                added = True
            
            # Dates
            if any(x in field_lower for x in [
                'date', 'birth', 'issue', 'expiry', 'valid', 'from', 'to'
            ]):
                categories["Dates"].append(field)
                added = True
            
            # Other
            if not added:
                categories["Other"].append(field)
        
        # Remove empty categories and sort
        return {k: sorted(v) for k, v in categories.items() if v}
    
    def _flatten_fields(self, categorized: Dict[str, List[str]]) -> List[str]:
        """Create flat list of all fields"""
        all_fields = []
        for fields in categorized.values():
            all_fields.extend(fields)
        return sorted(list(set(all_fields)))
