#!/usr/bin/env python3
"""
Extract structured fields from form image
"""

import sys
import argparse
from pathlib import Path

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.logger import setup_logger
from src.utils.file_handler import FileHandler
from src.preprocessing.image_enhancer import ImageEnhancer
from src.ocr.easy_ocr import EasyOCR
from src.extraction.field_extractor import FieldExtractor


def extract_form_fields(image_path: str, output_dir: str = "data/output"):
    """Extract structured fields from form"""
    
    logger = setup_logger()
    logger.info(f"Extracting fields from: {image_path}")
    
    # Load components
    file_handler = FileHandler()
    enhancer = ImageEnhancer()
    ocr = EasyOCR(config={'lang_list': ['en'], 'gpu': False})
    extractor = FieldExtractor()
    
    # Load and preprocess image
    logger.info("Loading and preprocessing image...")
    image = file_handler.load_image(image_path)
    enhanced_image = enhancer.enhance(image)
    
    # Perform OCR
    logger.info("Performing OCR...")
    ocr_results = ocr.recognize(enhanced_image)
    logger.info(f"Found {len(ocr_results)} text regions")
    
    # Convert to dict format
    ocr_dict_results = [result.to_dict() for result in ocr_results]
    
    # Extract structured fields
    logger.info("Extracting structured fields...")
    fields = extractor.extract_fields(ocr_dict_results)
    logger.info(f"Extracted {len(fields)} fields")
    
    # Prepare output
    output_data = {
        "image_path": str(image_path),
        "form_type": "birth_certificate",
        "num_fields_extracted": len(fields),
        "fields": extractor.to_dict(fields)
    }
    
    # Save results
    output_path = Path(output_dir) / "json" / f"{Path(image_path).stem}_fields.json"
    file_handler.ensure_directory(output_path.parent)
    file_handler.save_json(output_data, str(output_path))
    logger.info(f"Saved structured fields: {output_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("📋 EXTRACTED FORM FIELDS")
    print("="*60)
    for field_name, field_data in output_data["fields"].items():
        value = field_data["value"]
        conf = field_data["confidence"]
        print(f"{field_name:25s}: {value:30s} (conf: {conf:.2f})")
    print("="*60)
    
    return output_data


def main():
    parser = argparse.ArgumentParser(description="Extract structured fields from form")
    parser.add_argument("image_path", help="Path to form image")
    parser.add_argument("--output-dir", default="data/output")
    
    args = parser.parse_args()
    
    if not Path(args.image_path).exists():
        print(f"❌ Error: Image not found: {args.image_path}")
        return 1
    
    try:
        extract_form_fields(args.image_path, args.output_dir)
        print("\n✅ Success!")
        return 0
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
