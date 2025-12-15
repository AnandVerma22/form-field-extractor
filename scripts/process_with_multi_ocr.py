#!/usr/bin/env python3
"""
Process form with multiple OCR engines for best results
"""

import sys
import argparse
from pathlib import Path
import cv2
import numpy as np
from collections import Counter

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.logger import setup_logger
from src.utils.file_handler import FileHandler
from src.preprocessing.advanced_enhancer import AdvancedImageEnhancer
from src.ocr.easy_ocr import EasyOCR
from src.extraction.generic_form_analyzer import GenericFormAnalyzer


def multi_engine_ocr(image: np.ndarray, logger) -> list:
    """
    Run multiple OCR engines and combine results
    
    Args:
        image: Enhanced image
        logger: Logger instance
        
    Returns:
        Combined OCR results with best confidence
    """
    results_by_engine = {}
    
    # Engine 1: EasyOCR
    logger.info("Running EasyOCR...")
    try:
        easy_ocr = EasyOCR(config={'lang_list': ['en'], 'gpu': False})
        easy_results = easy_ocr.recognize(image)
        results_by_engine['easyocr'] = [r.to_dict() for r in easy_results]
        logger.info(f"  EasyOCR: {len(easy_results)} regions")
    except Exception as e:
        logger.warning(f"  EasyOCR failed: {e}")
        results_by_engine['easyocr'] = []
    
    # Could add more engines here (PaddleOCR, Tesseract, etc.)
    
    # For now, return EasyOCR results
    # In production, you'd merge results from multiple engines
    if results_by_engine['easyocr']:
        return results_by_engine['easyocr']
    
    return []


def process_form_improved(
    image_path: str,
    output_dir: str = "data/output",
    visualize: bool = False
):
    """Process form with improved preprocessing and multi-engine OCR"""
    
    logger = setup_logger()
    logger.info(f"🚀 Processing form with improved pipeline: {image_path}")
    
    # Load components
    file_handler = FileHandler()
    enhancer = AdvancedImageEnhancer()
    analyzer = GenericFormAnalyzer()
    
    # Load image
    logger.info("Loading image...")
    image = file_handler.load_image(image_path)
    
    # Advanced preprocessing
    logger.info("Applying advanced preprocessing...")
    logger.info("  • Upscaling 2x for better resolution")
    logger.info("  • Denoising")
    logger.info("  • Contrast enhancement (CLAHE)")
    logger.info("  • Sharpening")
    logger.info("  • Adaptive binarization")
    
    enhanced_image = enhancer.enhance_for_ocr(image)
    
    # Save preprocessed image
    preprocessed_dir = Path(output_dir).parent / "processed_images"
    file_handler.ensure_directory(preprocessed_dir)
    preprocessed_path = preprocessed_dir / f"{Path(image_path).stem}_advanced_preprocessed.jpg"
    file_handler.save_image(enhanced_image, str(preprocessed_path))
    logger.info(f"Saved preprocessed: {preprocessed_path}")
    
    # Multi-engine OCR
    logger.info("Running multi-engine OCR...")
    ocr_results = multi_engine_ocr(enhanced_image, logger)
    logger.info(f"Total text regions: {len(ocr_results)}")
    
    # Filter low confidence results
    min_confidence = 0.3
    filtered_results = [r for r in ocr_results if r['confidence'] >= min_confidence]
    logger.info(f"After filtering (conf >= {min_confidence}): {len(filtered_results)} regions")
    
    # Analyze form structure
    logger.info("Analyzing form structure...")
    analysis_result = analyzer.analyze_form(enhanced_image, filtered_results)
    
    logger.info(f"✅ Analysis complete!")
    logger.info(f"   Labels: {analysis_result['statistics']['num_labels']}")
    logger.info(f"   Fields: {analysis_result['statistics']['num_fields']}")
    logger.info(f"   Key-Value Pairs: {analysis_result['statistics']['num_key_value_pairs']}")
    
    # Save results
    output_path = Path(output_dir) / "json" / f"{Path(image_path).stem}_improved_analysis.json"
    file_handler.ensure_directory(output_path.parent)
    file_handler.save_json(analysis_result, str(output_path))
    logger.info(f"Saved analysis: {output_path}")
    
    # Clean output
    clean_output = {
        "form_type": "generic",
        "preprocessing": "advanced",
        "extracted_data": {
            pair['key']: pair['value']
            for pair in analysis_result['key_value_pairs']
        },
        "metadata": {
            "num_fields": len(analysis_result['key_value_pairs']),
            "average_confidence": np.mean([p['confidence'] for p in analysis_result['key_value_pairs']]) if analysis_result['key_value_pairs'] else 0,
            "high_confidence_fields": len([p for p in analysis_result['key_value_pairs'] if p['confidence'] > 0.7])
        }
    }
    
    clean_path = Path(output_dir) / "json" / f"{Path(image_path).stem}_improved_extracted.json"
    file_handler.save_json(clean_output, str(clean_path))
    logger.info(f"Saved clean data: {clean_path}")
    
    # Visualization
    if visualize:
        logger.info("Creating visualization...")
        vis_image = enhanced_image.copy()
        
        for element in analysis_result['elements']:
            if element['type'] in ['label', 'field']:
                bbox = element['bbox']
                color = (0, 0, 255) if element['type'] == 'label' else (0, 255, 0)
                points = [[int(p[0]), int(p[1])] for p in bbox]
                cv2.polylines(vis_image, [np.array(points)], True, color, 2)
        
        vis_path = Path(output_dir) / "visualizations" / f"{Path(image_path).stem}_improved.jpg"
        file_handler.ensure_directory(vis_path.parent)
        file_handler.save_image(vis_image, str(vis_path))
        logger.info(f"Saved visualization: {vis_path}")
    
    return clean_output


def main():
    parser = argparse.ArgumentParser(description="Process form with improved pipeline")
    parser.add_argument("image_path", help="Path to form image")
    parser.add_argument("--output-dir", default="data/output")
    parser.add_argument("--visualize", action="store_true")
    
    args = parser.parse_args()
    
    if not Path(args.image_path).exists():
        print(f"❌ Error: Image not found: {args.image_path}")
        return 1
    
    try:
        result = process_form_improved(args.image_path, args.output_dir, args.visualize)
        
        print("\n" + "="*70)
        print("📊 IMPROVED OCR RESULTS")
        print("="*70)
        print(f"Preprocessing: Advanced (upscale + denoise + CLAHE + sharpen + binary)")
        print(f"Fields extracted: {result['metadata']['num_fields']}")
        print(f"Average confidence: {result['metadata']['average_confidence']:.2f}")
        print(f"High confidence (>0.7): {result['metadata']['high_confidence_fields']}")
        
        if result['extracted_data']:
            print("\n" + "-"*70)
            print("📋 EXTRACTED DATA (Top 20):")
            print("-"*70)
            for idx, (key, value) in enumerate(list(result['extracted_data'].items())[:20], 1):
                print(f"{idx:2d}. {key[:35]:35s} → {value[:35]:35s}")
        
        print("\n" + "="*70)
        print("✅ Success! Check the improved results.")
        print("="*70)
        
        return 0
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
