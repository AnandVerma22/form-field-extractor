# 📋 Form Field Extractor

**Offline form field extraction using OCR and computer vision - No external APIs required!**

Extract structured data from form images (birth certificates, applications, surveys, etc.) using entirely offline models.

---

## 🎯 Features

- ✅ **100% Offline** - No internet required after setup
- ✅ **Multiple OCR Engines** - PaddleOCR, EasyOCR, Tesseract
- ✅ **Layout Detection** - Automatic form structure understanding
- ✅ **Field Extraction** - Text fields, checkboxes, tables
- ✅ **Multiple Output Formats** - JSON, CSV, Excel
- ✅ **Batch Processing** - Process multiple forms at once
- ✅ **Visualization** - See what was extracted

---

## 📦 Installation

### 1. Clone/Navigate to Project
```bash
cd form-field-extractor
```

### 2. Create Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Install Tesseract (Optional)
**Ubuntu/Debian:**
```bash
sudo apt-get install tesseract-ocr tesseract-ocr-eng
```

**macOS:**
```bash
brew install tesseract
```

**Windows:**
Download from: https://github.com/UB-Mannheim/tesseract/wiki

### 5. Download Models
```bash
python scripts/download_models.py
```

---

## 🚀 Quick Start

### Process a Single Image
```bash
python scripts/process_single_image.py data/sample_forms/birth_certificate.jpg
```

### Process Multiple Images
```bash
python scripts/process_batch.py data/raw_images/
```

### View Results
```bash
cat data/output/json/birth_certificate_extracted.json
```

---

## 📂 Project Structure

```
form-field-extractor/
├── data/
│   ├── raw_images/          # Input form images
│   ├── processed_images/    # Preprocessed images
│   └── output/              # Extraction results
├── models/                  # Downloaded offline models
├── src/
│   ├── preprocessing/       # Image enhancement
│   ├── ocr/                # OCR engines
│   ├── layout_analysis/    # Form structure detection
│   ├── extraction/         # Field extraction
│   └── postprocessing/     # Clean & validate
├── scripts/                # Executable scripts
├── notebooks/              # Jupyter tutorials
└── config.yaml            # Main configuration
```

---

## 🔧 Configuration

Edit `config.yaml` to customize:

```yaml
ocr:
  default_engine: "paddle"  # paddle, easy, tesseract
  
preprocessing:
  enhance:
    denoise: true
    sharpen: true
  
extraction:
  field_types:
    - "text"
    - "checkbox"
    - "date"
```

---

## 📖 Usage Examples

### Python API
```python
from src.extraction.field_extractor import FormExtractor

# Initialize extractor
extractor = FormExtractor()

# Extract fields
result = extractor.extract("path/to/form.jpg")

# Access data
print(result["fields"])
print(result["confidence"])
```

### Command Line
```bash
# Process with specific OCR engine
python scripts/process_single_image.py form.jpg --ocr paddle

# Save visualization
python scripts/process_single_image.py form.jpg --visualize

# Output to CSV
python scripts/process_single_image.py form.jpg --format csv
```

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/

# Run specific test
pytest tests/test_ocr.py

# With coverage
pytest --cov=src tests/
```

---

## 📊 Performance

| OCR Engine | Speed | Accuracy | Language Support |
|------------|-------|----------|------------------|
| PaddleOCR  | Fast  | High     | 80+ languages    |
| EasyOCR    | Medium| High     | 80+ languages    |
| Tesseract  | Fast  | Medium   | 100+ languages   |

---

## 🎓 Tutorials

Check out the Jupyter notebooks:

1. **01_data_exploration.ipynb** - Explore your forms
2. **02_preprocessing_demo.ipynb** - Image enhancement
3. **03_ocr_comparison.ipynb** - Compare OCR engines
4. **04_layout_detection.ipynb** - Detect form structure
5. **05_end_to_end_pipeline.ipynb** - Complete workflow

---

## 🐛 Troubleshooting

### Issue: "No module named 'paddleocr'"
**Solution:**
```bash
pip install paddleocr paddlepaddle
```

### Issue: "Tesseract not found"
**Solution:** Install Tesseract system package (see Installation)

### Issue: "Out of memory"
**Solution:** Reduce `batch_size` in `config.yaml`

### Issue: "Poor OCR accuracy"
**Solution:** 
- Try different OCR engine in `config.yaml`
- Enable preprocessing: `preprocessing.enhance.enabled: true`
- Check image quality (min 300 DPI recommended)

---

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create feature branch
3. Add tests
4. Submit pull request

---

## 📄 License

MIT License - See LICENSE file

---

## 🙏 Acknowledgments

- **PaddleOCR** - Fast and accurate OCR
- **EasyOCR** - Easy-to-use OCR
- **Tesseract** - Classic OCR engine
- **OpenCV** - Computer vision library

---

## 📧 Contact

For questions or issues, please open a GitHub issue.

---

**Happy Form Extracting! 📋✨**