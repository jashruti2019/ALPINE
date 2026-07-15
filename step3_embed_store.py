from sentence_transformers import SentenceTransformer
import chromadb
import json
from tqdm import tqdm

CHUNKS_FILE = 'chunks/all_chunks.json'
DB_PATH = './chroma_db'
COLLECTION_NAME = 'rbi_compliance'

# Load all chunks
with open(CHUNKS_FILE, encoding='utf-8') as f:
    chunks = json.load(f)

print(f'Loaded {len(chunks)} chunks')

# Load embedding model (downloads once, ~90MB)
print('Loading embedding model...')
model = SentenceTransformer('BAAI/bge-small-en-v1.5')

# Create embeddings for all chunks
print('Creating embeddings... (this takes a few minutes)')
texts = [c['text'] for c in chunks]
embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)

# Connect to ChromaDB
client = chromadb.PersistentClient(path=DB_PATH)

# Delete old collection if exists (fresh start)
try:
    client.delete_collection(COLLECTION_NAME)
    print('Deleted old collection')
except:
    pass

collection = client.create_collection(
    name=COLLECTION_NAME,
    metadata={'hnsw:space': 'cosine'}  # cosine similarity for legal text
)

# Store in batches of 100
batch_size = 100
for i in tqdm(range(0, len(chunks), batch_size), desc='Storing in ChromaDB'):
    batch = chunks[i:i+batch_size]
    collection.add(
        documents=[c['text'] for c in batch],
        embeddings=embeddings[i:i+batch_size].tolist(),
        metadatas=[{
            'source': c['source'],
            'category': c['category'],
            'chunk_index': c['chunk_index']
        } for c in batch],
        ids=[f'chunk_{i+j}' for j in range(len(batch))]
    )

print(f'\nDone! {len(chunks)} chunks stored in ChromaDB.')
print(f'Database saved at: {DB_PATH}')
