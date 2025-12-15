#!/usr/bin/env python3
"""
Form Field Analyzer using Llama 3.2 Vision
70-75% accuracy | $0 cost | ~40 seconds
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


def analyze_with_qwen(image_path: str, output_dir: str = "data/output"):
    """Analyze form using Llama 3.2 Vision"""
    
    logger = setup_logger()
    file_handler = FileHandler()
    
    print("\n" + "="*70)
    print("🤖 LLAMA 3.2 VISION FORM ANALYZER")
    print("="*70)
    print(f"Analyzing: {Path(image_path).name}")
    print("="*70 + "\n")
    
    prompt = """You are a form analysis expert. Look at this form image carefully.

Your task: Extract ALL field labels/questions that need to be filled.

Output format (be precise):
Legal Information:
- Date of Death
- Name of the Deceased
- Sex of the deceased

Statistical Information:
- Town/Village
- District

List every single field label you can see."""
    
    logger.info("Analyzing with Llama 3.2 Vision (this takes ~40 seconds)...")
    print("🔍 AI is examining the form...\n")
    
    try:
        response = ollama.chat(
            model='llama3.2-vision:11b',
            messages=[{
                'role': 'user',
                'content': prompt,
                'images': [image_path]
            }]
        )
        
        ai_response = response['message']['content']
        logger.info("✅ Analysis complete!")
        
        # FIXED PARSER - handles multiple formats
        lines = ai_response.split('\n')
        
        sections = []
        current_section = None
        current_fields = []
        
        for line in lines:
            line = line.strip()
            
            if not line:
                continue
            
            # Check for section headers (multiple formats)
            # Format 1: "Section Name: Legal Information"
            # Format 2: "Legal Information:"
            # Format 3: "**Legal Information**"
            if 'Section Name:' in line:
                if current_section and current_fields:
                    sections.append({
                        "section_name": current_section,
                        "fields": current_fields.copy()
                    })
                    current_fields = []
                current_section = line.split('Section Name:')[1].strip()
            elif line.endswith(':') and not line.startswith('-') and len(line.split()) <= 5:
                if current_section and current_fields:
                    sections.append({
                        "section_name": current_section,
                        "fields": current_fields.copy()
                    })
                    current_fields = []
                current_section = line[:-1].strip()
            elif line.startswith('**') and line.endswith('**'):
                if current_section and current_fields:
                    sections.append({
                        "section_name": current_section,
                        "fields": current_fields.copy()
                    })
                    current_fields = []
                current_section = line.strip('*').strip()
            
            # Check for fields
            elif line.startswith('-') or line.startswith('*') or re.match(r'^\d+\.', line):
                field = re.sub(r'^[-*]\s*', '', line)
                field = re.sub(r'^\d+\.\s*', '', field)
                field = field.strip()
                if len(field) > 2 and field not in current_fields:
                    current_fields.append(field)
        
        # Add last section
        if current_section and current_fields:
            sections.append({
                "section_name": current_section,
                "fields": current_fields.copy()
            })
        
        # Calculate total
        total_fields = sum(len(s['fields']) for s in sections)
        
        # Display results
        print("="*70)
        print("📋 LLAMA 3.2 VISION RESULTS")
        print("="*70)
        print(f"Total Fields Found: {total_fields}\n")
        
        for section in sections:
            print(f"\n{section['section_name']}:")
            print("-" * 70)
            for idx, field in enumerate(section['fields'], 1):
                print(f"  {idx}. {field}")
        
        # Flat list
        all_fields = []
        for section in sections:
            all_fields.extend(section['fields'])
        
        print("\n" + "="*70)
        print("💡 COMPLETE FIELD LIST:")
        print("="*70)
        
        unique_fields = sorted(set(all_fields))
        for idx, field in enumerate(unique_fields, 1):
            print(f"{idx:3d}. {field}")
        
        print("\n" + "="*70)
        print("✅ Analysis Complete!")
        print(f"   Model: Llama 3.2 Vision 11B")
        print(f"   Fields Found: {total_fields}")
        print(f"   Unique Fields: {len(unique_fields)}")
        print(f"   Cost: $0")
        print("="*70)
        
        # Save
        result = {
            "form_name": Path(image_path).stem,
            "model": "llama3.2-vision:11b",
            "total_fields": total_fields,
            "sections": sections,
            "all_fields": unique_fields,
            "raw_response": ai_response
        }
        
        output_path = Path(output_dir) / "json" / f"{Path(image_path).stem}_llama32vision.json"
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
        description="Analyze form using Llama 3.2 Vision (70-75% accuracy)"
    )
    parser.add_argument("image_path", help="Path to form image")
    parser.add_argument("--output-dir", default="data/output")
    
    args = parser.parse_args()
    
    if not Path(args.image_path).exists():
        print(f"❌ Error: File not found")
        return 1
    
    analyze_with_qwen(args.image_path, args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
