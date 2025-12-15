#!/usr/bin/env python3
"""
Form Field Analyzer
Shows you what fields/questions are in any form
"""

import sys
import argparse
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.logger import setup_logger
from src.utils.file_handler import FileHandler
from src.preprocessing.advanced_enhancer import AdvancedImageEnhancer
from src.ocr.easy_ocr import EasyOCR
from src.extraction.form_field_identifier import FormFieldIdentifier


def analyze_form(image_path: str, output_dir: str = "data/output"):
    """Analyze what fields are in the form"""
    
    logger = setup_logger()
    
    print("\n" + "="*70)
    print("📋 FORM FIELD ANALYZER")
    print("="*70)
    print(f"Analyzing: {Path(image_path).name}")
    print("="*70 + "\n")
    
    # Initialize
    file_handler = FileHandler()
    enhancer = AdvancedImageEnhancer()
    ocr = EasyOCR(config={'lang_list': ['en'], 'gpu': False})
    identifier = FormFieldIdentifier()
    
    # Load
    logger.info("Loading form...")
    image = file_handler.load_image(image_path)
    
    # Preprocess
    logger.info("Preprocessing...")
    enhanced = enhancer.enhance_for_ocr(image)
    
    # OCR
    logger.info("Running OCR...")
    ocr_results = ocr.recognize(enhanced)
    ocr_dict = [r.to_dict() for r in ocr_results]
    logger.info(f"Found {len(ocr_dict)} text regions")
    
    # Identify fields
    logger.info("Identifying form fields...")
    result = identifier.identify_fields(ocr_dict)
    
    # Save
    output_path = Path(output_dir) / "json" / f"{Path(image_path).stem}_field_analysis.json"
    file_handler.ensure_directory(output_path.parent)
    file_handler.save_json(result, str(output_path))
    
    # Display results
    print("\n" + "="*70)
    print("📊 FORM ANALYSIS RESULTS")
    print("="*70)
    print(f"Total Fields Found: {result['total_fields_identified']}\n")
    
    print(result['form_description'])
    
    print("="*70)
    print("✅ This tells you what information the form is asking for!")
    print("="*70)
    
    # Print raw list for easy reference
    print("\n" + "="*70)
    print("📝 COMPLETE FIELD LIST:")
    print("="*70)
    for idx, field in enumerate(result['all_fields'], 1):
        print(f"{idx:3d}. {field}")
    print("="*70)
    
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Analyze what fields are present in any form"
    )
    parser.add_argument("image_path", help="Path to form image")
    parser.add_argument("--output-dir", default="data/output")
    
    args = parser.parse_args()
    
    if not Path(args.image_path).exists():
        print(f"❌ Error: File not found")
        return 1
    
    try:
        analyze_form(args.image_path, args.output_dir)
        return 0
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
