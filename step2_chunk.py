from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
import json

INPUT_FOLDER = 'extracted_texts'
OUTPUT_FILE = 'chunks/all_chunks.json'
os.makedirs('chunks', exist_ok=True)

# Map filename to category and source name
FILE_METADATA = {
    'NBFC Master Direction.txt': {'source': 'NBFC Master Direction 2023', 'category': 'nbfc_rules'},
    'NBFC FAQ.txt':              {'source': 'NBFC FAQ', 'category': 'nbfc_rules'},
    'KYC Master Direction.txt':  {'source': 'KYC Master Direction 2016', 'category': 'kyc_aml'},
    'Digital Lending Guidelines.txt': {'source': 'Digital Lending Guidelines 2022', 'category': 'digital_lending'},
    'IRACP norms.txt':           {'source': 'IRACP Norms - NPA Classification', 'category': 'credit_norms'},
    'Credit Information Companies directions.txt': {'source': 'Credit Info Companies Direction', 'category': 'credit_norms'},
    'Key Fact Statement KFS.txt': {'source': 'Key Fact Statement Circular', 'category': 'pricing'},
    'Penal charges loans circular.txt': {'source': 'Penal Charges Circular 2023', 'category': 'pricing'},
    'Prevention of Money Laundering Act 2002.txt': {'source': 'PMLA 2002', 'category': 'acts'},
    'RBI Act 1934.txt':          {'source': 'RBI Act 1934', 'category': 'acts'},
}

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=['\n\n', '\n', '. ', ' ']
)

all_chunks = []

for filename in os.listdir(INPUT_FOLDER):
    if not filename.endswith('.txt'):
        continue

    filepath = os.path.join(INPUT_FOLDER, filename)
    with open(filepath, encoding='utf-8') as f:
        text = f.read()

    pieces = splitter.split_text(text)
    meta = FILE_METADATA.get(filename, {'source': filename, 'category': 'general'})

    for i, piece in enumerate(pieces):
        all_chunks.append({
            'text': piece,
            'source': meta['source'],
            'category': meta['category'],
            'chunk_index': i,
            'filename': filename
        })

    print(f'{filename}: {len(pieces)} chunks')

with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    json.dump(all_chunks, f, indent=2, ensure_ascii=False)

print(f'\nTotal chunks: {len(all_chunks)}')
print(f'Saved to: {OUTPUT_FILE}')
