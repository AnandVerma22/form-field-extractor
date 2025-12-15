#!/usr/bin/env python3
"""
What Does This Form Ask For?
Analyzes ANY form and tells you what details it's asking for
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
from src.extraction.universal_field_extractor import UniversalFieldExtractor


def analyze_form(image_path: str, output_dir: str = "data/output"):
    """Tell user what details the form is asking for"""
    
    logger = setup_logger()
    
    print("\n" + "="*70)
    print("📋 WHAT DOES THIS FORM ASK FOR?")
    print("="*70)
    print(f"Analyzing: {Path(image_path).name}")
    print("="*70 + "\n")
    
    # Initialize
    file_handler = FileHandler()
    enhancer = AdvancedImageEnhancer()
    ocr = EasyOCR(config={'lang_list': ['en'], 'gpu': False})
    extractor = UniversalFieldExtractor()
    
    # Process
    logger.info("Loading form...")
    image = file_handler.load_image(image_path)
    
    logger.info("Preprocessing...")
    enhanced = enhancer.enhance_for_ocr(image)
    
    logger.info("Reading form text...")
    ocr_results = ocr.recognize(enhanced)
    ocr_dict = [r.to_dict() for r in ocr_results]
    logger.info(f"Found {len(ocr_dict)} text regions")
    
    logger.info("Extracting field details...")
    result = extractor.extract_fields(ocr_dict)
    
    logger.info(f"✅ Found {result['total_fields']} fields!")
    
    # Display results
    print("\n" + "="*70)
    print("📝 THIS FORM IS ASKING FOR:")
    print("="*70)
    print(f"Total: {result['total_fields']} pieces of information\n")
    
    # Show by category
    for category, fields in result['fields_by_category'].items():
        if fields:
            print(f"\n{category}:")
            print("-" * 70)
            for idx, field in enumerate(fields, 1):
                print(f"  {idx}. {field}")
    
    print("\n" + "="*70)
    print("💡 COMPLETE LIST OF DETAILS NEEDED:")
    print("="*70)
    
    for idx, field in enumerate(result['field_list'], 1):
        print(f"{idx:3d}. {field}")
    
    print("\n" + "="*70)
    print("✅ This is what you need to provide to fill this form!")
    print("="*70)
    
    # Save
    output_path = Path(output_dir) / "json" / f"{Path(image_path).stem}_details_required.json"
    file_handler.ensure_directory(output_path.parent)
    file_handler.save_json(result, str(output_path))
    logger.info(f"Saved: {output_path}")
    
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Analyze what details any form is asking for"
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
