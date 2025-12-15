#!/usr/bin/env python3
"""
FAST Form Analyzer using Ollama (text-only, much faster)
"""

import sys
import json
import ollama
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.logger import setup_logger
from src.utils.file_handler import FileHandler
from src.ocr.easy_ocr import EasyOCR
from src.preprocessing.advanced_enhancer import AdvancedImageEnhancer


def analyze_form_fast(image_path: str, output_dir: str = "data/output"):
    """Fast analysis using OCR + Ollama text model"""
    
    logger = setup_logger()
    file_handler = FileHandler()
    
    print("\n" + "="*70)
    print("⚡ FAST AI FORM ANALYZER (Ollama + OCR)")
    print("="*70)
    print(f"Analyzing: {Path(image_path).name}")
    print("="*70 + "\n")
    
    # Step 1: OCR (fast)
    logger.info("Running OCR...")
    enhancer = AdvancedImageEnhancer()
    ocr = EasyOCR(config={'lang_list': ['en'], 'gpu': False})
    
    image = file_handler.load_image(image_path)
    enhanced = enhancer.enhance_for_ocr(image)
    ocr_results = ocr.recognize(enhanced)
    
    # Get all OCR text
    all_text = "\n".join([r.text for r in ocr_results])
    logger.info(f"Extracted {len(all_text)} characters")
    
    # Step 2: AI analysis (fast text model)
    logger.info("Analyzing with AI...")
    print("🤖 AI is analyzing the text (5-10 seconds)...\n")
    
    prompt = f"""This is OCR text from a form. Identify all the field labels/questions.

OCR Text:
{all_text[:3000]}

Task: List all field names you can identify.
Output format - just a simple list:
- Field name 1
- Field name 2
etc.

Focus on field labels, not values."""
    
    try:
        # Use fast text model (not vision)
        response = ollama.chat(
            model='llama3.2:3b',  # Much faster than vision model!
            messages=[{
                'role': 'user',
                'content': prompt
            }]
        )
        
        ai_response = response['message']['content']
        logger.info("AI analysis complete!")
        
        # Parse fields
        import re
        fields = []
        lines = ai_response.split('\n')
        
        for line in lines:
            line = line.strip()
            line = re.sub(r'^[-*•]\s*', '', line)
            
            if len(line) > 3 and not line.endswith(':'):
                fields.append(line)
        
        # Display
        print("="*70)
        print(f"📋 FOUND {len(fields)} FIELDS")
        print("="*70)
        
        for idx, field in enumerate(fields, 1):
            print(f"{idx:3d}. {field}")
        
        print("\n" + "="*70)
        print("✅ Done in seconds - 100% FREE!")
        print("="*70)
        
        # Save
        result = {
            "total_fields": len(fields),
            "fields": fields,
            "ocr_text_sample": all_text[:500]
        }
        
        output_path = Path(output_dir) / "json" / f"{Path(image_path).stem}_fast_analysis.json"
        file_handler.ensure_directory(output_path.parent)
        file_handler.save_json(result, str(output_path))
        
        return result
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return None


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Fast form analysis")
    parser.add_argument("image_path")
    parser.add_argument("--output-dir", default="data/output")
    
    args = parser.parse_args()
    
    if not Path(args.image_path).exists():
        print("❌ File not found")
        return 1
    
    analyze_form_fast(args.image_path, args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
