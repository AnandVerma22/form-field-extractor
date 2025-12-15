#!/usr/bin/env python3
"""
FREE Form Field Analyzer using Ollama + Llama Vision
100% FREE - No API costs - Runs locally
"""

import sys
import json
import re
import ollama
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.logger import setup_logger
from src.utils.file_handler import FileHandler


def analyze_form_with_ollama(image_path: str, output_dir: str = "data/output"):
    """Analyze form using FREE Ollama + Llama Vision"""
    
    logger = setup_logger()
    file_handler = FileHandler()
    
    print("\n" + "="*70)
    print("🤖 FREE AI FORM ANALYZER (Ollama + Llama Vision)")
    print("="*70)
    print(f"Analyzing: {Path(image_path).name}")
    print("="*70 + "\n")
    
    # Simpler prompt that works better
    prompt = """Look at this form image carefully.

List ALL the field labels/questions you see in the form.
Just list the field names, one per line.
Focus on what information is being ASKED for, not filled values.

Example format:
- Date of Birth
- Father's Name
- Mobile Number
etc."""
    
    logger.info("Analyzing with Llama Vision AI...")
    print("🔍 AI is examining the form (this takes ~30 seconds)...\n")
    
    try:
        # Call Ollama
        response = ollama.chat(
            model='llama3.2-vision:11b',
            messages=[{
                'role': 'user',
                'content': prompt,
                'images': [image_path]
            }]
        )
        
        ai_response = response['message']['content']
        logger.info("AI analysis complete!")
        
        # Parse field list from response
        fields = []
        lines = ai_response.split('\n')
        
        for line in lines:
            line = line.strip()
            # Remove bullet points, dashes, asterisks
            line = re.sub(r'^[-*•]\s*', '', line)
            
            # Skip empty lines and section headers
            if len(line) > 3 and not line.endswith(':') and line[0].isupper():
                fields.append(line)
        
        # Organize by category
        categorized = {
            "Personal Details": [],
            "Contact Information": [],
            "Address": [],
            "Family/Parent Details": [],
            "Identification": [],
            "Education & Employment": [],
            "Dates": [],
            "Other": []
        }
        
        for field in fields:
            field_lower = field.lower()
            added = False
            
            if any(x in field_lower for x in ['name', 'sex', 'gender', 'child']):
                if any(x in field_lower for x in ['father', 'mother', 'parent']):
                    categorized["Family/Parent Details"].append(field)
                else:
                    categorized["Personal Details"].append(field)
                added = True
            
            if any(x in field_lower for x in ['mobile', 'phone', 'email', 'contact']):
                categorized["Contact Information"].append(field)
                added = True
            
            if any(x in field_lower for x in ['address', 'house', 'locality', 'district', 'state', 'pin']):
                categorized["Address"].append(field)
                added = True
            
            if any(x in field_lower for x in ['father', 'mother', 'parent']) and not added:
                categorized["Family/Parent Details"].append(field)
                added = True
            
            if any(x in field_lower for x in ['aadhar', 'aadhaar', 'id', 'number', 'registration']):
                categorized["Identification"].append(field)
                added = True
            
            if any(x in field_lower for x in ['education', 'occupation', 'qualification']):
                categorized["Education & Employment"].append(field)
                added = True
            
            if any(x in field_lower for x in ['date', 'birth']):
                categorized["Dates"].append(field)
                added = True
            
            if not added:
                categorized["Other"].append(field)
        
        # Remove duplicates
        for cat in categorized:
            categorized[cat] = sorted(list(set(categorized[cat])))
        
        # Display results
        print("="*70)
        print("📋 FORM FIELDS DETECTED")
        print("="*70)
        print(f"Total Fields: {len(fields)}\n")
        
        for category, field_list in categorized.items():
            if field_list:
                print(f"\n{category}:")
                print("-" * 70)
                for idx, field in enumerate(field_list, 1):
                    print(f"  {idx}. {field}")
        
        print("\n" + "="*70)
        print("💡 COMPLETE LIST:")
        print("="*70)
        
        unique_fields = sorted(list(set(fields)))
        for idx, field in enumerate(unique_fields, 1):
            print(f"{idx:3d}. {field}")
        
        print("\n" + "="*70)
        print("✅ Analysis complete - 100% FREE!")
        print("="*70)
        
        # Save results
        result = {
            "total_fields": len(fields),
            "categories": {k: v for k, v in categorized.items() if v},
            "complete_list": unique_fields,
            "raw_ai_response": ai_response
        }
        
        output_path = Path(output_dir) / "json" / f"{Path(image_path).stem}_ai_analysis.json"
        file_handler.ensure_directory(output_path.parent)
        file_handler.save_json(result, str(output_path))
        logger.info(f"Saved: {output_path}")
        
        return result
    
    except Exception as e:
        logger.error(f"Error: {e}")
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Analyze form using FREE Ollama AI"
    )
    parser.add_argument("image_path", help="Path to form image")
    parser.add_argument("--output-dir", default="data/output")
    
    args = parser.parse_args()
    
    if not Path(args.image_path).exists():
        print(f"❌ Error: File not found")
        return 1
    
    analyze_form_with_ollama(args.image_path, args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
