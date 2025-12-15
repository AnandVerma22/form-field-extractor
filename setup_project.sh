#!/bin/bash

# Create project root
mkdir -p form-field-extractor
cd form-field-extractor

# Create main directories
mkdir -p data/{raw_images,processed_images,sample_forms,output/{json,csv,visualizations}}
mkdir -p models/{ocr/{paddleocr,easyocr,tesseract_data},layout/{layoutlmv3,detectron2},vision_language/{florence,blip}}
mkdir -p src/{preprocessing,ocr,layout_analysis,extraction,postprocessing,models_manager,utils}
mkdir -p scripts
mkdir -p notebooks
mkdir -p tests
mkdir -p api
mkdir -p configs
mkdir -p logs
mkdir -p docs

# Create Python __init__.py files
touch src/__init__.py
touch src/preprocessing/__init__.py
touch src/ocr/__init__.py
touch src/layout_analysis/__init__.py
touch src/extraction/__init__.py
touch src/postprocessing/__init__.py
touch src/models_manager/__init__.py
touch src/utils/__init__.py
touch tests/__init__.py
touch api/__init__.py

# Create preprocessing module files
touch src/preprocessing/image_enhancer.py
touch src/preprocessing/deskew.py
touch src/preprocessing/binarization.py
touch src/preprocessing/resize.py

# Create OCR module files
touch src/ocr/paddle_ocr.py
touch src/ocr/easy_ocr.py
touch src/ocr/tesseract_ocr.py
touch src/ocr/ocr_base.py

# Create layout analysis module files
touch src/layout_analysis/layout_detector.py
touch src/layout_analysis/table_detector.py
touch src/layout_analysis/field_detector.py
touch src/layout_analysis/line_detector.py

# Create extraction module files
touch src/extraction/field_extractor.py
touch src/extraction/checkbox_detector.py
touch src/extraction/key_value_matcher.py
touch src/extraction/coordinate_mapper.py

# Create postprocessing module files
touch src/postprocessing/text_cleaner.py
touch src/postprocessing/validator.py
touch src/postprocessing/formatter.py

# Create models_manager module files
touch src/models_manager/model_downloader.py
touch src/models_manager/model_loader.py
touch src/models_manager/model_config.py

# Create utils module files
touch src/utils/logger.py
touch src/utils/file_handler.py
touch src/utils/visualizer.py
touch src/utils/metrics.py

# Create script files
touch scripts/download_models.py
touch scripts/process_single_image.py
touch scripts/process_batch.py
touch scripts/train_custom_model.py
touch scripts/evaluate.py

# Create notebook files
touch notebooks/01_data_exploration.ipynb
touch notebooks/02_preprocessing_demo.ipynb
touch notebooks/03_ocr_comparison.ipynb
touch notebooks/04_layout_detection.ipynb
touch notebooks/05_end_to_end_pipeline.ipynb

# Create test files
touch tests/test_preprocessing.py
touch tests/test_ocr.py
touch tests/test_extraction.py
touch tests/test_integration.py

# Create API files
touch api/app.py
touch api/routes.py
touch api/schemas.py

# Create config files
touch configs/ocr_config.yaml
touch configs/layout_config.yaml
touch configs/extraction_config.yaml

# Create log files
touch logs/preprocessing.log
touch logs/ocr.log
touch logs/extraction.log

# Create documentation files
touch docs/installation.md
touch docs/usage.md
touch docs/models.md
touch docs/api_reference.md
touch docs/architecture.md

# Create root files
touch README.md
touch requirements.txt
touch setup.py
touch config.yaml
touch .gitignore

echo "✅ Project structure created successfully!"
echo "📁 Location: $(pwd)"
tree -L 3 -I '__pycache__|*.pyc'
