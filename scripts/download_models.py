#!/usr/bin/env python3
"""
Download all required offline models for form field extraction
"""

import os
import sys
from pathlib import Path

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

def download_paddleocr_models():
    """Download PaddleOCR models"""
    print("\n📦 Downloading PaddleOCR models...")
    try:
        from paddleocr import PaddleOCR
        
        # Initialize PaddleOCR (will auto-download models)
        print("   ⏳ Downloading English detection model...")
        ocr = PaddleOCR(
            use_angle_cls=True,
            lang='en',
            use_gpu=False
        )
        
        print("   ✅ PaddleOCR models downloaded successfully!")
        
        # Test with dummy data to ensure models are loaded
        print("   ⏳ Testing PaddleOCR...")
        import numpy as np
        dummy_image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        _ = ocr.ocr(dummy_image, cls=True)
        print("   ✅ PaddleOCR test successful!")
        
        return True
    except Exception as e:
        print(f"   ❌ Failed to download PaddleOCR models: {e}")
        return False


def download_easyocr_models():
    """Download EasyOCR models"""
    print("\n📦 Downloading EasyOCR models...")
    try:
        import easyocr
        
        # Initialize EasyOCR (will auto-download models)
        print("   ⏳ Downloading English recognition model...")
        reader = easyocr.Reader(['en'], gpu=False, verbose=False)
        
        print("   ✅ EasyOCR models downloaded successfully!")
        
        # Test with dummy data
        print("   ⏳ Testing EasyOCR...")
        import numpy as np
        dummy_image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        _ = reader.readtext(dummy_image)
        print("   ✅ EasyOCR test successful!")
        
        return True
    except Exception as e:
        print(f"   ❌ Failed to download EasyOCR models: {e}")
        return False


def check_tesseract():
    """Check if Tesseract is installed"""
    print("\n📦 Checking Tesseract installation...")
    try:
        import pytesseract
        from PIL import Image
        import numpy as np
        
        # Create dummy image
        dummy_image = Image.fromarray(np.ones((100, 100, 3), dtype=np.uint8) * 255)
        
        # Try to get version
        version = pytesseract.get_tesseract_version()
        print(f"   ✅ Tesseract {version} is installed!")
        
        # Test OCR
        print("   ⏳ Testing Tesseract...")
        _ = pytesseract.image_to_string(dummy_image)
        print("   ✅ Tesseract test successful!")
        
        return True
    except pytesseract.TesseractNotFoundError:
        print("   ⚠️  Tesseract not found. Please install:")
        print("      Ubuntu/Debian: sudo apt-get install tesseract-ocr")
        print("      macOS: brew install tesseract")
        print("      Windows: https://github.com/UB-Mannheim/tesseract/wiki")
        return False
    except Exception as e:
        print(f"   ❌ Tesseract check failed: {e}")
        return False


def create_model_directories():
    """Create necessary model directories"""
    print("\n📁 Creating model directories...")
    
    models_dir = project_root / "models"
    directories = [
        models_dir / "ocr" / "paddleocr",
        models_dir / "ocr" / "easyocr",
        models_dir / "ocr" / "tesseract_data",
        models_dir / "layout" / "layoutlmv3",
        models_dir / "layout" / "detectron2",
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        print(f"   ✅ Created: {directory}")
    
    return True


def main():
    """Main download function"""
    print("="*60)
    print("🚀 Form Field Extractor - Model Downloader")
    print("="*60)
    
    # Create directories
    create_model_directories()
    
    # Track results
    results = {
        "PaddleOCR": False,
        "EasyOCR": False,
        "Tesseract": False
    }
    
    # Download models
    results["PaddleOCR"] = download_paddleocr_models()
    results["EasyOCR"] = download_easyocr_models()
    results["Tesseract"] = check_tesseract()
    
    # Summary
    print("\n" + "="*60)
    print("📊 Download Summary:")
    print("="*60)
    
    for model, success in results.items():
        status = "✅" if success else "❌"
        print(f"   {status} {model}")
    
    # Final message
    all_success = all(results.values())
    
    print("\n" + "="*60)
    if all_success:
        print("🎉 All models downloaded successfully!")
        print("   You can now run: python scripts/process_single_image.py")
    else:
        print("⚠️  Some models failed to download.")
        print("   The application will still work with available models.")
        print("   Check the errors above for details.")
    print("="*60)
    
    return 0 if all_success else 1


if __name__ == "__main__":
    sys.exit(main())
