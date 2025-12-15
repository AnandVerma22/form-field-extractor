#!/usr/bin/env python3
"""
Process a single form image and extract fields
"""

import sys
import argparse
from pathlib import Path
import cv2
import numpy as np

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.logger import setup_logger
from src.utils.file_handler import FileHandler
from src.preprocessing.image_enhancer import ImageEnhancer


def process_image(
    image_path: str,
    output_dir: str = "data/output",
    visualize: bool = False,
    ocr_engine: str = "easy"
):
    """Process a single form image"""
    
    # Setup logger
    logger = setup_logger()
    logger.info(f"Processing image: {image_path}")
    
    # Initialize components
    file_handler = FileHandler()
    enhancer = ImageEnhancer()
    
    # Load image
    logger.info("Loading image...")
    image = file_handler.load_image(image_path)
    logger.info(f"Image shape: {image.shape}")
    
    # Preprocess image
    logger.info("Preprocessing image...")
    enhanced_image = enhancer.enhance(image)
    
    # Save preprocessed image
    preprocessed_dir = Path(output_dir).parent / "processed_images"
    file_handler.ensure_directory(preprocessed_dir)
    preprocessed_path = preprocessed_dir / f"{Path(image_path).stem}_preprocessed.jpg"
    file_handler.save_image(enhanced_image, str(preprocessed_path))
    logger.info(f"Saved preprocessed image: {preprocessed_path}")
    
    # Initialize OCR
    logger.info(f"Initializing {ocr_engine.upper()} OCR...")
    if ocr_engine.lower() == "easy":
        from src.ocr.easy_ocr import EasyOCR
        ocr = EasyOCR(config={'lang_list': ['en'], 'gpu': False})
    elif ocr_engine.lower() == "paddle":
        from src.ocr.paddle_ocr import PaddleOCR
        ocr = PaddleOCR(config={'lang': 'en', 'use_gpu': False})
    else:
        raise ValueError(f"OCR engine '{ocr_engine}' not implemented")
    
    # Perform OCR
    logger.info("Performing OCR...")
    ocr_results = ocr.recognize(enhanced_image)
    logger.info(f"Found {len(ocr_results)} text regions")
    
    # Prepare output data
    output_data = {
        "image_path": str(image_path),
        "image_shape": {
            "height": image.shape[0],
            "width": image.shape[1],
            "channels": image.shape[2] if len(image.shape) > 2 else 1
        },
        "ocr_engine": ocr_engine,
        "num_regions": len(ocr_results),
        "regions": []
    }
    
    # Process each OCR result
    for idx, result in enumerate(ocr_results):
        region_data = {
            "id": idx,
            "text": result.text,
            "confidence": float(result.confidence),
            "bbox": result.bbox,
            "center": result.get_center(),
            "width_height": result.get_width_height()
        }
        output_data["regions"].append(region_data)
        
        logger.info(f"Region {idx}: '{result.text}' (conf: {result.confidence:.2f})")
    
    # Save JSON output
    json_output_dir = Path(output_dir) / "json"
    file_handler.ensure_directory(json_output_dir)
    json_output_path = json_output_dir / f"{Path(image_path).stem}_extracted.json"
    file_handler.save_json(output_data, str(json_output_path))
    logger.info(f"Saved JSON results: {json_output_path}")
    
    # Save CSV output
    csv_output_dir = Path(output_dir) / "csv"
    file_handler.ensure_directory(csv_output_dir)
    csv_output_path = csv_output_dir / f"{Path(image_path).stem}_extracted.csv"
    csv_data = [
        {
            "id": r["id"],
            "text": r["text"],
            "confidence": r["confidence"],
            "center_x": r["center"][0],
            "center_y": r["center"][1],
            "width": r["width_height"][0],
            "height": r["width_height"][1]
        }
        for r in output_data["regions"]
    ]
    file_handler.save_csv(csv_data, str(csv_output_path))
    logger.info(f"Saved CSV results: {csv_output_path}")
    
    # Visualize if requested
    if visualize:
        logger.info("Creating visualization...")
        vis_image = enhanced_image.copy()
        
        for result in ocr_results:
            # Draw bounding box
            points = result.get_bbox_points()
            points_array = np.array(points, dtype=np.int32)
            cv2.polylines(vis_image, [points_array], True, (0, 255, 0), 2)
            
            # Draw text
            center = result.get_center()
            cv2.putText(
                vis_image,
                f"{result.confidence:.2f}",
                (center[0], center[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1
            )
        
        # Save visualization
        vis_output_dir = Path(output_dir) / "visualizations"
        file_handler.ensure_directory(vis_output_dir)
        vis_output_path = vis_output_dir / f"{Path(image_path).stem}_visualized.jpg"
        file_handler.save_image(vis_image, str(vis_output_path))
        logger.info(f"Saved visualization: {vis_output_path}")
    
    logger.info("✅ Processing complete!")
    return output_data


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Process a single form image")
    parser.add_argument("image_path", help="Path to input image")
    parser.add_argument("--output-dir", default="data/output")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--ocr", choices=["easy", "paddle"], default="easy")
    
    args = parser.parse_args()
    
    if not Path(args.image_path).exists():
        print(f"❌ Error: Image not found: {args.image_path}")
        return 1
    
    try:
        result = process_image(
            args.image_path,
            args.output_dir,
            args.visualize,
            args.ocr
        )
        
        print("\n" + "="*60)
        print("📊 EXTRACTION SUMMARY")
        print("="*60)
        print(f"Image: {args.image_path}")
        print(f"Text regions found: {result['num_regions']}")
        print(f"OCR engine: {result['ocr_engine']}")
        print("="*60)
        
        if result['num_regions'] > 0:
            print("\nExtracted text:")
            print("-" * 60)
            for region in result['regions'][:15]:
                print(f"  • {region['text']} (conf: {region['confidence']:.2f})")
            if result['num_regions'] > 15:
                print(f"  ... and {result['num_regions'] - 15} more regions")
        
        print("\n✅ Success!")
        return 0
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
