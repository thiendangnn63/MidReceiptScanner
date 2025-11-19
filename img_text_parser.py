import os
import cv2
import json
import re
import pytesseract
import numpy as np
from img_perspective_transform import get_warped_image

INPUT_FOLDER = "receipts"
OUTPUT_JSON = "all_receipts.json"

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def extract_text_from_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    text = pytesseract.image_to_string(thresh, lang='eng', config='--psm 6')
    return text

def parse_receipt_data(text, filename):
    lines = text.split('\n')
    data = {
        "File": filename,
        "Vendor": "UNKNOWN", 
        "Date": "UNKNOWN", 
        "Total": "UNKNOWN"
    }

    for line in lines:
        if line.strip():
            data["Vendor"] = line.strip()
            break
    
    cleaned_text = text.upper()
    
    date_pattern = r'(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})'
    date_match = re.search(date_pattern, cleaned_text)
    if date_match:
        data["Date"] = date_match.group(1)

    total_pattern = r'(?:TOTAL|AMOUNT DUE|BALANCE).*?(\d{1,}[,\.\s]?\d{1,})'
    total_match = re.search(total_pattern, cleaned_text, re.IGNORECASE)
    if total_match:
        total_value = total_match.group(1).replace(',', '')
        data["Total"] = total_value
        
    return data

def process_batch():
    all_receipts_data = []
    
    if not os.path.exists(INPUT_FOLDER):
        print(f"Error: Input folder '{INPUT_FOLDER}' not found.")
        return

    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    files = [f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith(valid_extensions)]
    
    print(f"Found {len(files)} images in {INPUT_FOLDER}...")

    for i, filename in enumerate(files):
        image_path = os.path.join(INPUT_FOLDER, filename)
        print(f"[{i+1}/{len(files)}] Processing {filename}...")
        
        try:
            warped_image = get_warped_image(image_path)
            
            if warped_image is None:
                print(f"  -> Warning: Could not detect receipt in {filename}. Skipping.")
                continue
                
            raw_text = extract_text_from_image(warped_image)
            
            structured_data = parse_receipt_data(raw_text, filename)
            
            all_receipts_data.append(structured_data)
            print(f"  -> Success: Found Total {structured_data['Total']}")

        except Exception as e:
            print(f"  -> Error processing {filename}: {e}")

    try:
        with open(OUTPUT_JSON, 'w') as f:
            json.dump(all_receipts_data, f, indent=4)
    except Exception as e:
        print(f"Error saving JSON file: {e}")

if __name__ == "__main__":
    process_batch()