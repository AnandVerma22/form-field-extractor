"""
Vision-Language Model based form extraction
Works with ANY form type without templates
"""

import torch
import numpy as np
from PIL import Image
from typing import Dict, List, Any, Optional
import json
import re


class VLMFormExtractor:
    """
    General-purpose form extractor using Vision-Language Models
    Supports ANY form type without predefined templates
    """
    
    def __init__(self, model_name: str = "microsoft/Florence-2-base"):
        """
        Initialize VLM extractor
        
        Args:
            model_name: HuggingFace model to use
        """
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._load_model()
    
    def _load_model(self):
        """Load Vision-Language Model"""
        try:
            from transformers import AutoProcessor, AutoModelForCausalLM
            
            print(f"Loading {self.model_name}...")
            self.processor = AutoProcessor.from_pretrained(
                self.model_name, 
                trust_remote_code=True
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            ).to(self.device)
            print("✅ Model loaded successfully!")
            
        except Exception as e:
            print(f"⚠️  Could not load VLM: {e}")
            print("Falling back to OCR + LLM approach...")
            self.model = None
            self.processor = None
    
    def extract_form_data(
        self, 
        image: np.ndarray,
        form_type: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Extract data from any form image
        
        Args:
            image: Form image (numpy array)
            form_type: Optional hint about form type
            
        Returns:
            Structured form data
        """
        # Convert numpy to PIL
        if isinstance(image, np.ndarray):
            image_pil = Image.fromarray(image)
        else:
            image_pil = image
        
        # Step 1: Understand form type if not provided
        if not form_type:
            form_type = self._identify_form_type(image_pil)
        
        # Step 2: Extract all text with visual understanding
        extracted_text = self._extract_text_with_vision(image_pil)
        
        # Step 3: Extract structured fields
        structured_data = self._extract_structured_fields(
            image_pil, 
            form_type,
            extracted_text
        )
        
        return {
            "form_type": form_type,
            "extracted_data": structured_data,
            "raw_text": extracted_text,
            "extraction_method": "vision_language_model"
        }
    
    def _identify_form_type(self, image: Image.Image) -> str:
        """Identify what type of form this is"""
        
        if self.model is None:
            return "unknown"
        
        prompt = "<DETAILED_CAPTION>"
        
        try:
            inputs = self.processor(
                text=prompt,
                images=image,
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=100
                )
            
            caption = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )[0]
            
            # Analyze caption to determine form type
            caption_lower = caption.lower()
            
            if "birth" in caption_lower:
                return "birth_certificate"
            elif "death" in caption_lower:
                return "death_certificate"
            elif "tax" in caption_lower:
                return "tax_form"
            elif "application" in caption_lower:
                return "application_form"
            elif "registration" in caption_lower:
                return "registration_form"
            else:
                return "general_form"
                
        except Exception as e:
            print(f"Error identifying form type: {e}")
            return "unknown"
    
    def _extract_text_with_vision(self, image: Image.Image) -> str:
        """Extract all text using visual understanding"""
        
        if self.model is None:
            return ""
        
        prompt = "<OCR>"
        
        try:
            inputs = self.processor(
                text=prompt,
                images=image,
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=1024
                )
            
            text = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )[0]
            
            return text
            
        except Exception as e:
            print(f"Error extracting text: {e}")
            return ""
    
    def _extract_structured_fields(
        self,
        image: Image.Image,
        form_type: str,
        raw_text: str
    ) -> Dict[str, str]:
        """
        Extract structured fields using visual question answering
        """
        
        if self.model is None:
            return self._extract_with_ocr_fallback(raw_text, form_type)
        
        # Define questions based on form type
        questions = self._get_questions_for_form_type(form_type)
        
        extracted_fields = {}
        
        for field_name, question in questions.items():
            try:
                # Visual Question Answering
                answer = self._ask_visual_question(image, question)
                extracted_fields[field_name] = answer
            except Exception as e:
                print(f"Error extracting {field_name}: {e}")
                extracted_fields[field_name] = ""
        
        return extracted_fields
    
    def _get_questions_for_form_type(self, form_type: str) -> Dict[str, str]:
        """Get relevant questions based on form type"""
        
        common_questions = {
            "full_name": "What is the full name?",
            "date": "What is the date?",
            "signature": "Is there a signature?",
        }
        
        if form_type == "birth_certificate":
            return {
                **common_questions,
                "child_name": "What is the child's name?",
                "date_of_birth": "What is the date of birth?",
                "place_of_birth": "What is the place of birth?",
                "father_name": "What is the father's name?",
                "mother_name": "What is the mother's name?",
                "sex": "What is the sex/gender?",
                "registration_number": "What is the registration number?",
            }
        elif form_type == "death_certificate":
            return {
                **common_questions,
                "deceased_name": "What is the deceased person's name?",
                "date_of_death": "What is the date of death?",
                "place_of_death": "What is the place of death?",
                "cause_of_death": "What is the cause of death?",
                "age_at_death": "What was the age at death?",
            }
        else:
            # General form - extract common fields
            return common_questions
    
    def _ask_visual_question(self, image: Image.Image, question: str) -> str:
        """Ask a question about the image"""
        
        prompt = f"<CAPTION>{question}"
        
        try:
            inputs = self.processor(
                text=prompt,
                images=image,
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=50
                )
            
            answer = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )[0]
            
            return answer.strip()
            
        except Exception as e:
            return ""
    
    def _extract_with_ocr_fallback(
        self,
        raw_text: str,
        form_type: str
    ) -> Dict[str, str]:
        """Fallback to OCR-based extraction if VLM fails"""
        
        # Use regex patterns to extract common fields
        extracted = {}
        
        # Date patterns
        date_pattern = r'\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b'
        dates = re.findall(date_pattern, raw_text)
        if dates:
            extracted["date"] = dates[0]
        
        # Name patterns (basic)
        name_pattern = r'[A-Z][a-z]+\s+[A-Z][a-z]+'
        names = re.findall(name_pattern, raw_text)
        if names:
            extracted["name"] = names[0]
        
        return extracted


class LLMPostProcessor:
    """
    Use LLM to clean and structure extracted data
    Falls back to local processing if API not available
    """
    
    def __init__(self, use_api: bool = False):
        self.use_api = use_api
    
    def process_extracted_data(
        self,
        raw_data: Dict[str, Any],
        form_type: str
    ) -> Dict[str, Any]:
        """
        Clean and structure the extracted data
        
        Args:
            raw_data: Raw extracted data
            form_type: Type of form
            
        Returns:
            Cleaned and structured data
        """
        
        if self.use_api:
            return self._process_with_llm_api(raw_data, form_type)
        else:
            return self._process_locally(raw_data, form_type)
    
    def _process_locally(
        self,
        raw_data: Dict[str, Any],
        form_type: str
    ) -> Dict[str, Any]:
        """Process without external API"""
        
        cleaned_data = {}
        
        for field_name, value in raw_data.get("extracted_data", {}).items():
            # Clean the value
            cleaned_value = self._clean_field_value(value, field_name)
            cleaned_data[field_name] = cleaned_value
        
        return {
            "form_type": form_type,
            "fields": cleaned_data,
            "confidence": "local_processing"
        }
    
    def _clean_field_value(self, value: str, field_name: str) -> str:
        """Clean individual field value"""
        
        if not value:
            return ""
        
        # Remove extra whitespace
        value = " ".join(value.split())
        
        # Field-specific cleaning
        if "date" in field_name.lower():
            # Standardize date format
            value = re.sub(r'(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})', r'\1/\2/\3', value)
        
        elif "name" in field_name.lower():
            # Title case for names
            value = value.title()
        
        return value
    
    def _process_with_llm_api(
        self,
        raw_data: Dict[str, Any],
        form_type: str
    ) -> Dict[str, Any]:
        """Process using LLM API (Claude, GPT, etc.)"""
        
        # This would call an LLM API to clean and structure data
        # For now, fall back to local processing
        return self._process_locally(raw_data, form_type)
