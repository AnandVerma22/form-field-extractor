#!/usr/bin/env python3
"""
Standalone Document Extractor
Extract data from ANY document type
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
from src.extraction.standalone_extractor import UniversalDocumentExtractor


def extract_document(image_path: str, output_dir: str = "data/output"):
    """Extract data from any document"""
    
    logger = setup_logger()
    print("\n" + "="*70)
    print("📄 UNIVERSAL DOCUMENT EXTRACTOR")
    print("="*70)
    logger.info(f"Processing: {image_path}")
    
    # Initialize
    file_handler = FileHandler()
    enhancer = AdvancedImageEnhancer()
    ocr = EasyOCR(config={'lang_list': ['en'], 'gpu': False})
    extractor = UniversalDocumentExtractor()
    
    # Load
    logger.info("Loading document...")
    image = file_handler.load_image(image_path)
    
    # Preprocess
    logger.info("Preprocessing...")
    enhanced = enhancer.enhance_for_ocr(image)
    
    # OCR
    logger.info("Running OCR...")
    ocr_results = ocr.recognize(enhanced)
    ocr_text = " ".join([r.text for r in ocr_results])
    logger.info(f"Extracted {len(ocr_text)} characters")
    
    # Extract
    logger.info("Extracting fields...")
    result = extractor.extract(enhanced, ocr_text)
    
    logger.info(f"✅ Extraction complete!")
    logger.info(f"Document type: {result['document_type']}")
    
    # Save
    output_path = Path(output_dir) / "json" / f"{Path(image_path).stem}_extracted.json"
    file_handler.ensure_directory(output_path.parent)
    file_handler.save_json(result, str(output_path))
    logger.info(f"Saved: {output_path}")
    
    # Display results
    print("\n" + "="*70)
    print(f"📋 RESULTS")
    print("="*70)
    print(f"Document Type: {result['document_type'].upper().replace('_', ' ')}")
    print(f"Total Fields Found: {result['total_fields_found']}")
    
    for category, fields in result['extracted_data'].items():
        if fields:
            print(f"\n{category.upper().replace('_', ' ')}:")
            print("-" * 70)
            for key, value in fields.items():
                print(f"  • {key:30s}: {value[:40]}")
    
    print("\n" + "="*70)
    print("✅ SUPPORTED DOCUMENTS:")
    print("="*70)
    print("  • Ration Card        • PAN Card           • Aadhar Card")
    print("  • Caste Certificate  • Job Application    • Bank Forms")
    print("  • Passport           • Driving License    • Voter ID")
    print("  • Birth Certificate  • Death Certificate  • Salary Slip")
    print("  • And ANY other document!")
    print("="*70)
    
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Extract data from ANY document - completely standalone"
    )
    parser.add_argument("image_path", help="Path to document image")
    parser.add_argument("--output-dir", default="data/output")
    
    args = parser.parse_args()
    
    if not Path(args.image_path).exists():
        print(f"❌ Error: File not found")
        return 1
    
    try:
        extract_document(args.image_path, args.output_dir)
        return 0
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
