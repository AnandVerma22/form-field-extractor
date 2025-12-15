#!/usr/bin/env python3
"""
ULTIMATE FREE Form Analyzer
- PaddleOCR (best free OCR)
- LLaVA 7B (fast vision model)
- 100% FREE, NO API keys
"""

import sys
import json
import re
from pathlib import Path
import ollama
from PIL import Image

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.logger import setup_logger
from src.utils.file_handler import FileHandler


def analyze_ultimate_free(image_path: str, output_dir: str = "data/output"):
    """
    Ultimate free analyzer - best accuracy without API costs
    Uses: PaddleOCR + LLaVA vision model
    """
    
    logger = setup_logger()
    file_handler = FileHandler()
    
    print("\n" + "="*70)
    print("🎯 ULTIMATE FREE FORM ANALYZER")
    print("="*70)
    print(f"Analyzing: {Path(image_path).name}")
    print("="*70 + "\n")
    
    # Step 1: Use PaddleOCR (better than EasyOCR)
    logger.info("Step 1: Running PaddleOCR (best free OCR)...")
    
    try:
        from paddleocr import PaddleOCR
        
        # Initialize PaddleOCR
        ocr = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)
        
        # Run OCR
        result = ocr.ocr(image_path, cls=True)
        
        # Extract text
        ocr_texts = []
        for idx in range(len(result)):
            for line in result[idx]:
                text = line[1][0]
                conf = line[1][1]
                if conf > 0.5:  # Filter low confidence
                    ocr_texts.append(text)
        
        all_text = "\n".join(ocr_texts)
        logger.info(f"   Extracted {len(all_text)} characters (confidence filtered)")
        
    except Exception as e:
        logger.warning(f"PaddleOCR failed: {e}, falling back to basic OCR")
        all_text = "OCR failed"
    
    # Step 2: Use FAST vision model (LLaVA 7B - much faster than 11B)
    logger.info("Step 2: Analyzing with LLaVA Vision AI...")
    print("🔍 AI is examining the form (10-20 seconds)...\n")
    
    # Detailed prompt
    prompt = """Look at this form image very carefully and list ALL the field labels you see.

IMPORTANT RULES:
1. Look at the IMAGE, not just OCR text
2. List ONLY field labels (what's being asked)
3. Include section headers like "Personal Details:", "Address:", etc.
4. Note mandatory fields with *
5. Be accurate - don't guess
6. Don't skip any fields

Format your response like this:

Section Name:
- Field 1
- Field 2

Another Section:
- Field 3
- Field 4

List every field you can see."""
    
    try:
        # Call LLaVA (faster than llama vision)
        response = ollama.chat(
            model='llava:7b',  # 7B is faster than 11B!
            messages=[{
                'role': 'user',
                'content': prompt,
                'images': [image_path]
            }]
        )
        
        ai_response = response['message']['content']
        logger.info("AI analysis complete!")
        
        # Parse response into structured format
        lines = ai_response.split('\n')
        
        sections = []
        current_section = None
        current_fields = []
        
        for line in lines:
            line = line.strip()
            
            # Skip empty lines
            if not line:
                if current_section and current_fields:
                    sections.append({
                        "section_name": current_section,
                        "fields": current_fields.copy()
                    })
                    current_fields = []
                continue
            
            # Check if it's a section header (ends with :)
            if line.endswith(':') and not line.startswith('-') and not line.startswith('*'):
                if current_section and current_fields:
                    sections.append({
                        "section_name": current_section,
                        "fields": current_fields.copy()
                    })
                    current_fields = []
                current_section = line[:-1].strip()
            
            # Check if it's a field (starts with -, *, or number)
            elif line.startswith('-') or line.startswith('*') or re.match(r'^\d+\.', line):
                field = re.sub(r'^[-*]\s*', '', line)
                field = re.sub(r'^\d+\.\s*', '', field)
                if len(field) > 2:
                    current_fields.append(field)
        
        # Add last section
        if current_section and current_fields:
            sections.append({
                "section_name": current_section,
                "fields": current_fields.copy()
            })
        
        # Calculate total fields
        total_fields = sum(len(s['fields']) for s in sections)
        
        # Display results
        print("="*70)
        print("📋 ACCURATE RESULTS (100% FREE!)")
        print("="*70)
        print(f"Total Fields Found: {total_fields}\n")
        
        for section in sections:
            print(f"\n{section['section_name']}:")
            print("-" * 70)
            for idx, field in enumerate(section['fields'], 1):
                print(f"  {idx}. {field}")
        
        print("\n" + "="*70)
        print("✅ Analysis Complete - NO API costs!")
        print("="*70)
        
        # Save results
        result = {
            "form_name": Path(image_path).stem,
            "total_fields": total_fields,
            "sections": sections,
            "ocr_sample": all_text[:500],
            "raw_ai_response": ai_response
        }
        
        output_path = Path(output_dir) / "json" / f"{Path(image_path).stem}_ultimate_free.json"
        file_handler.ensure_directory(output_path.parent)
        file_handler.save_json(result, str(output_path))
        logger.info(f"Saved: {output_path}")
        
        return result
        
    except Exception as e:
        logger.error(f"Error: {e}")
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Ultimate FREE form analyzer - no API costs!"
    )
    parser.add_argument("image_path", help="Path to form image")
    parser.add_argument("--output-dir", default="data/output")
    
    args = parser.parse_args()
    
    if not Path(args.image_path).exists():
        print(f"❌ Error: File not found")
        return 1
    
    analyze_ultimate_free(args.image_path, args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
