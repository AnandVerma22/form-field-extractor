#!/usr/bin/env python3
"""
General form extractor - works with ANY form type
Uses hybrid approach: OCR + Layout Analysis + Semantic Understanding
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
from src.extraction.generic_form_analyzer import GenericFormAnalyzer
from src.extraction.hybrid_general_extractor import SmartFormExtractor


def extract_general_form(image_path: str, output_dir: str = "data/output"):
    """Extract data from any form using hybrid general approach"""
    
    logger = setup_logger()
    logger.info(f"🎯 General Form Extraction: {image_path}")
    
    # Initialize components
    file_handler = FileHandler()
    enhancer = AdvancedImageEnhancer()
    ocr = EasyOCR(config={'lang_list': ['en'], 'gpu': False})
    layout_analyzer = GenericFormAnalyzer()
    smart_extractor = SmartFormExtractor()
    
    # Load and preprocess
    logger.info("📥 Loading image...")
    image = file_handler.load_image(image_path)
    
    logger.info("🔧 Preprocessing...")
    enhanced = enhancer.enhance_for_ocr(image)
    
    # OCR
    logger.info("📝 Running OCR...")
    ocr_results = ocr.recognize(enhanced)
    ocr_dict = [r.to_dict() for r in ocr_results]
    logger.info(f"   Found {len(ocr_dict)} text regions")
    
    # Layout analysis
    logger.info("🏗️  Analyzing layout...")
    layout_analysis = layout_analyzer.analyze_form(enhanced, ocr_dict)
    logger.info(f"   Detected {len(layout_analysis.get('key_value_pairs', []))} key-value pairs")
    
    # Smart extraction
    logger.info("🤖 Extracting with AI...")
    result = smart_extractor.extract(enhanced, ocr_dict, layout_analysis)
    
    logger.info(f"✅ Extraction complete!")
    logger.info(f"   Form type: {result.get('form_type', 'unknown')}")
    logger.info(f"   Fields extracted: {result.get('fields_extracted', 0)}")
    
    # Save results
    output_path = Path(output_dir) / "json" / f"{Path(image_path).stem}_general_extracted.json"
    file_handler.ensure_directory(output_path.parent)
    file_handler.save_json(result, str(output_path))
    logger.info(f"💾 Saved: {output_path}")
    
    # Print results
    print("\n" + "="*70)
    print("🎯 GENERAL FORM EXTRACTION RESULTS")
    print("="*70)
    print(f"Form Type: {result.get('form_type', 'unknown')}")
    print(f"Extraction Method: {result.get('extraction_method', 'hybrid')}")
    print(f"Fields Extracted: {result.get('fields_extracted', 0)}")
    print(f"Confidence: {result.get('metadata', {}).get('confidence', 'unknown')}")
    
    extracted_data = result.get('extracted_data', {})
    if extracted_data:
        print("\n" + "-"*70)
        print("📋 EXTRACTED FIELDS:")
        print("-"*70)
        
        for idx, (field_name, value) in enumerate(extracted_data.items(), 1):
            print(f"{idx:2d}. {field_name:30s}: {value[:40]}")
    
    print("\n" + "-"*70)
    print("🔍 SAMPLE RAW KEY-VALUE PAIRS (for reference):")
    print("-"*70)
    raw_pairs = result.get('raw_key_value_pairs', [])
    for idx, pair in enumerate(raw_pairs[:5], 1):
        key = pair.get('key', '')[:30]
        value = pair.get('value', '')[:30]
        conf = pair.get('confidence', 0)
        print(f"{idx}. {key:30s} → {value:30s} (conf: {conf:.2f})")
    
    print("="*70)
    print("✅ Works with ANY form type - no templates needed!")
    print("="*70)
    
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Extract data from ANY form type (general approach)"
    )
    parser.add_argument("image_path", help="Path to form image")
    parser.add_argument("--output-dir", default="data/output")
    
    args = parser.parse_args()
    
    if not Path(args.image_path).exists():
        print(f"❌ Error: Image not found")
        return 1
    
    try:
        extract_general_form(args.image_path, args.output_dir)
        return 0
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
