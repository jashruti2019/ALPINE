import pdfplumber
import os

INPUT_FOLDER = 'compliance_docs'
OUTPUT_FOLDER = 'extracted_texts'
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def extract_text_from_pdf(pdf_path):
    text = ''
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + '\n'
    return text

# Walk through all subfolders and find every PDF
for root, dirs, files in os.walk(INPUT_FOLDER):
    for filename in files:
        if filename.endswith('.pdf'):
            pdf_path = os.path.join(root, filename)
            print(f'Extracting: {filename}')

            text = extract_text_from_pdf(pdf_path)

            # Save as .txt with same name
            out_name = filename.replace('.pdf', '.txt')
            out_path = os.path.join(OUTPUT_FOLDER, out_name)
            with open(out_path, 'w', encoding='utf-8') as f:
                f.write(text)

            print(f'  Saved: {out_name} ({len(text)} characters)')

print('\nAll PDFs extracted!')
