#!/usr/bin/env python3
"""
Extract data from ANY form type using Vision-Language Models
Truly general approach - no templates needed!
"""

import sys
import argparse
from pathlib import Path
import cv2

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.logger import setup_logger
from src.utils.file_handler import FileHandler
from src.preprocessing.advanced_enhancer import AdvancedImageEnhancer
from src.extraction.vlm_form_extractor import VLMFormExtractor, LLMPostProcessor


def extract_any_form(
    image_path: str,
    output_dir: str = "data/output",
    form_type: str = None
):
    """Extract data from any form type"""
    
    logger = setup_logger()
    logger.info(f"🤖 General AI-powered form extraction: {image_path}")
    
    # Load components
    file_handler = FileHandler()
    enhancer = AdvancedImageEnhancer()
    extractor = VLMFormExtractor()
    post_processor = LLMPostProcessor()
    
    # Load and preprocess
    logger.info("Loading and preprocessing image...")
    image = file_handler.load_image(image_path)
    enhanced = enhancer.enhance_for_ocr(image)
    
    # Extract with VLM
    logger.info("Extracting with Vision-Language Model...")
    result = extractor.extract_form_data(enhanced, form_type)
    
    logger.info(f"Detected form type: {result['form_type']}")
    logger.info(f"Fields extracted: {len(result['extracted_data'])}")
    
    # Post-process with LLM
    logger.info("Cleaning and structuring data...")
    structured_result = post_processor.process_extracted_data(
        result,
        result['form_type']
    )
    
    # Save results
    output_path = Path(output_dir) / "json" / f"{Path(image_path).stem}_vlm_extracted.json"
    file_handler.ensure_directory(output_path.parent)
    file_handler.save_json(structured_result, str(output_path))
    logger.info(f"Saved: {output_path}")
    
    # Print results
    print("\n" + "="*70)
    print("🤖 AI-POWERED FORM EXTRACTION RESULTS")
    print("="*70)
    print(f"Form Type: {structured_result['form_type']}")
    print(f"Extraction Method: Vision-Language Model")
    print(f"Fields Extracted: {len(structured_result['fields'])}")
    
    print("\n" + "-"*70)
    print("EXTRACTED FIELDS:")
    print("-"*70)
    
    for field_name, value in structured_result['fields'].items():
        print(f"  {field_name:30s}: {value}")
    
    print("="*70)
    
    return structured_result


def main():
    parser = argparse.ArgumentParser(
        description="Extract data from ANY form type (birth, death, tax, etc.)"
    )
    parser.add_argument("image_path", help="Path to form image")
    parser.add_argument("--form-type", help="Optional: birth_certificate, death_certificate, tax_form, etc.")
    parser.add_argument("--output-dir", default="data/output")
    
    args = parser.parse_args()
    
    if not Path(args.image_path).exists():
        print(f"❌ Error: Image not found")
        return 1
    
    try:
        extract_any_form(args.image_path, args.output_dir, args.form_type)
        print("\n✅ Success! Works with ANY form type!")
        return 0
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
