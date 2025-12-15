#!/usr/bin/env python3
"""
Setup script to create complete form-field-extractor project structure
"""

import os
from pathlib import Path

# Define project structure
structure = {
    "data": {
        "raw_images": {},
        "processed_images": {},
        "sample_forms": {},
        "output": {
            "json": {},
            "csv": {},
            "visualizations": {}
        }
    },
    "models": {
        "ocr": {
            "paddleocr": {},
            "easyocr": {},
            "tesseract_data": {}
        },
        "layout": {
            "layoutlmv3": {},
            "detectron2": {}
        },
        "vision_language": {
            "florence": {},
            "blip": {}
        }
    },
    "src": {
        "preprocessing": {
            "__init__.py": "",
            "image_enhancer.py": "",
            "deskew.py": "",
            "binarization.py": "",
            "resize.py": ""
        },
        "ocr": {
            "__init__.py": "",
            "paddle_ocr.py": "",
            "easy_ocr.py": "",
            "tesseract_ocr.py": "",
            "ocr_base.py": ""
        },
        "layout_analysis": {
            "__init__.py": "",
            "layout_detector.py": "",
            "table_detector.py": "",
            "field_detector.py": "",
            "line_detector.py": ""
        },
        "extraction": {
            "__init__.py": "",
            "field_extractor.py": "",
            "checkbox_detector.py": "",
            "key_value_matcher.py": "",
            "coordinate_mapper.py": ""
        },
        "postprocessing": {
            "__init__.py": "",
            "text_cleaner.py": "",
            "validator.py": "",
            "formatter.py": ""
        },
        "models_manager": {
            "__init__.py": "",
            "model_downloader.py": "",
            "model_loader.py": "",
            "model_config.py": ""
        },
        "utils": {
            "__init__.py": "",
            "logger.py": "",
            "file_handler.py": "",
            "visualizer.py": "",
            "metrics.py": ""
        },
        "__init__.py": ""
    },
    "scripts": {
        "download_models.py": "",
        "process_single_image.py": "",
        "process_batch.py": "",
        "train_custom_model.py": "",
        "evaluate.py": ""
    },
    "notebooks": {
        "01_data_exploration.ipynb": "",
        "02_preprocessing_demo.ipynb": "",
        "03_ocr_comparison.ipynb": "",
        "04_layout_detection.ipynb": "",
        "05_end_to_end_pipeline.ipynb": ""
    },
    "tests": {
        "__init__.py": "",
        "test_preprocessing.py": "",
        "test_ocr.py": "",
        "test_extraction.py": "",
        "test_integration.py": ""
    },
    "api": {
        "__init__.py": "",
        "app.py": "",
        "routes.py": "",
        "schemas.py": ""
    },
    "configs": {
        "ocr_config.yaml": "",
        "layout_config.yaml": "",
        "extraction_config.yaml": ""
    },
    "logs": {
        "preprocessing.log": "",
        "ocr.log": "",
        "extraction.log": ""
    },
    "docs": {
        "installation.md": "",
        "usage.md": "",
        "models.md": "",
        "api_reference.md": "",
        "architecture.md": ""
    },
    "README.md": "",
    "requirements.txt": "",
    "setup.py": "",
    "config.yaml": "",
    ".gitignore": ""
}

def create_structure(base_path, structure):
    """Recursively create directory structure"""
    for name, content in structure.items():
        path = base_path / name
        
        if isinstance(content, dict):
            # It's a directory
            path.mkdir(parents=True, exist_ok=True)
            print(f"📁 Created directory: {path}")
            create_structure(path, content)
        else:
            # It's a file
            path.touch(exist_ok=True)
            print(f"📄 Created file: {path}")

def main():
    # Create project root
    project_name = "form-field-extractor"
    base_path = Path.cwd() / project_name
    
    print(f"🚀 Creating project structure at: {base_path}\n")
    
    # Create base directory
    base_path.mkdir(exist_ok=True)
    
    # Create structure
    create_structure(base_path, structure)
    
    print(f"\n✅ Project structure created successfully!")
    print(f"📁 Location: {base_path}")
    print(f"\n📝 Next steps:")
    print(f"   cd {project_name}")
    print(f"   python -m venv venv")
    print(f"   source venv/bin/activate  # On Windows: venv\\Scripts\\activate")
    print(f"   pip install -r requirements.txt")

if __name__ == "__main__":
    main()