#!/usr/bin/env python3
"""
Process ANY form using generic layout analysis
No predefined templates required!
"""

import sys
import argparse
from pathlib import Path
import cv2

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.logger import setup_logger
from src.utils.file_handler import FileHandler
from src.preprocessing.image_enhancer import ImageEnhancer
from src.ocr.easy_ocr import EasyOCR
from src.extraction.generic_form_analyzer import GenericFormAnalyzer


def process_generic_form(
    image_path: str,
    output_dir: str = "data/output",
    visualize: bool = False
):
    """
    Process any form without predefined template
    
    Args:
        image_path: Path to form image
        output_dir: Output directory
        visualize: Whether to create visualization
    """
    
    logger = setup_logger()
    logger.info(f"🔍 Analyzing generic form: {image_path}")
    
    # Initialize components
    file_handler = FileHandler()
    enhancer = ImageEnhancer()
    ocr = EasyOCR(config={'lang_list': ['en'], 'gpu': False})
    analyzer = GenericFormAnalyzer()
    
    # Load and preprocess
    logger.info("Loading image...")
    image = file_handler.load_image(image_path)
    
    logger.info("Preprocessing...")
    enhanced_image = enhancer.enhance(image)
    
    # OCR
    logger.info("Performing OCR...")
    ocr_results = ocr.recognize(enhanced_image)
    logger.info(f"Found {len(ocr_results)} text regions")
    
    # Convert to dict
    ocr_dict = [result.to_dict() for result in ocr_results]
    
    # Analyze form structure
    logger.info("Analyzing form structure...")
    analysis_result = analyzer.analyze_form(enhanced_image, ocr_dict)
    
    logger.info(f"✅ Analysis complete!")
    logger.info(f"   Labels: {analysis_result['statistics']['num_labels']}")
    logger.info(f"   Fields: {analysis_result['statistics']['num_fields']}")
    logger.info(f"   Checkboxes: {analysis_result['statistics']['num_checkboxes']}")
    logger.info(f"   Key-Value Pairs: {analysis_result['statistics']['num_key_value_pairs']}")
    
    # Save results
    output_path = Path(output_dir) / "json" / f"{Path(image_path).stem}_generic_analysis.json"
    file_handler.ensure_directory(output_path.parent)
    file_handler.save_json(analysis_result, str(output_path))
    logger.info(f"Saved analysis: {output_path}")
    
    # Create clean output (just key-value pairs)
    clean_output = {
        "form_type": "generic",
        "extracted_data": {
            pair['key']: pair['value']
            for pair in analysis_result['key_value_pairs']
        },
        "metadata": {
            "num_fields": len(analysis_result['key_value_pairs']),
            "confidence_scores": [
                pair['confidence']
                for pair in analysis_result['key_value_pairs']
            ]
        }
    }
    
    clean_path = Path(output_dir) / "json" / f"{Path(image_path).stem}_extracted_data.json"
    file_handler.save_json(clean_output, str(clean_path))
    logger.info(f"Saved clean data: {clean_path}")
    
    # Visualize if requested
    if visualize:
        logger.info("Creating visualization...")
        vis_image = enhanced_image.copy()
        
        # Draw all elements
        for element in analysis_result['elements']:
            bbox = element['bbox']
            elem_type = element['type']
            
            # Color by type
            if elem_type == 'label':
                color = (0, 0, 255)  # Red
            elif elem_type == 'field':
                color = (0, 255, 0)  # Green
            elif elem_type == 'checkbox':
                color = (255, 0, 0)  # Blue
            else:
                color = (128, 128, 128)  # Gray
            
            # Draw bbox
            points = [[int(p[0]), int(p[1])] for p in bbox]
            cv2.polylines(vis_image, [np.array(points)], True, color, 2)
            
            # Draw type label
            center = element['center']
            cv2.putText(
                vis_image,
                elem_type[:3].upper(),
                (center[0] - 15, center[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1
            )
        
        # Draw key-value connections
        for pair in analysis_result['key_value_pairs']:
            if 'label_bbox' in pair and 'value_bbox' in pair:
                # Get centers
                label_center = [
                    sum(p[0] for p in pair['label_bbox']) // 4,
                    sum(p[1] for p in pair['label_bbox']) // 4
                ]
                value_center = [
                    sum(p[0] for p in pair['value_bbox']) // 4,
                    sum(p[1] for p in pair['value_bbox']) // 4
                ]
                
                # Draw connection line
                cv2.line(
                    vis_image,
                    tuple(label_center),
                    tuple(value_center),
                    (255, 255, 0),  # Cyan
                    1
                )
        
        vis_path = Path(output_dir) / "visualizations" / f"{Path(image_path).stem}_generic_analysis.jpg"
        file_handler.ensure_directory(vis_path.parent)
        file_handler.save_image(vis_image, str(vis_path))
        logger.info(f"Saved visualization: {vis_path}")
    
    return analysis_result


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Process any form without predefined templates"
    )
    parser.add_argument("image_path", help="Path to form image")
    parser.add_argument("--output-dir", default="data/output")
    parser.add_argument("--visualize", action="store_true")
    
    args = parser.parse_args()
    
    if not Path(args.image_path).exists():
        print(f"❌ Error: Image not found: {args.image_path}")
        return 1
    
    try:
        result = process_generic_form(
            args.image_path,
            args.output_dir,
            args.visualize
        )
        
        # Print summary
        print("\n" + "="*70)
        print("📊 GENERIC FORM ANALYSIS RESULTS")
        print("="*70)
        print(f"Form Type: Generic (no template required)")
        print(f"Elements Detected:")
        print(f"  • Labels: {result['statistics']['num_labels']}")
        print(f"  • Fields: {result['statistics']['num_fields']}")
        print(f"  • Checkboxes: {result['statistics']['num_checkboxes']}")
        print(f"  • Key-Value Pairs: {result['statistics']['num_key_value_pairs']}")
        
        if result['key_value_pairs']:
            print("\n" + "-"*70)
            print("📋 EXTRACTED KEY-VALUE PAIRS:")
            print("-"*70)
            
            for idx, pair in enumerate(result['key_value_pairs'][:20], 1):
                key = pair['key'][:40]
                value = pair['value'][:40]
                conf = pair['confidence']
                print(f"{idx:2d}. {key:40s} → {value:40s} (conf: {conf:.2f})")
            
            if len(result['key_value_pairs']) > 20:
                print(f"\n... and {len(result['key_value_pairs']) - 20} more pairs")
        
        print("\n" + "="*70)
        print("✅ Success! Results saved to:")
        print(f"   JSON: {args.output_dir}/json/")
        print(f"   Visualizations: {args.output_dir}/visualizations/")
        print("="*70)
        
        return 0
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    import numpy as np
    sys.exit(main())