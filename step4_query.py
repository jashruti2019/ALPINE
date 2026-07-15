from sentence_transformers import SentenceTransformer
import chromadb

DB_PATH = './chroma_db'
COLLECTION_NAME = 'rbi_compliance'

model = SentenceTransformer('BAAI/bge-small-en-v1.5')
client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_collection(COLLECTION_NAME)

# Updated queries to reflect RAG's actual role
RETRIEVAL_QUERIES = [
    {
        "label": "Loan Amount and Exposure Limits",
        "query": "loan amount exposure limit income ratio repayment capacity NBFC lending ceiling borrower"
    },
    {
        "label": "Loan Purpose Validity",
        "query": "loan purpose speculative prohibited lending NBFC acceptable end use funds"
    },
    {
        "label": "Digital Lending Consent Rules",
        "query": "digital lending app borrower consent data privacy loan disbursement chatbot RBI guidelines LSP"
    },
    {
        "label": "Self-Employed Income Norms",
        "query": "self-employed ITR income tax return income proof employment verification loan eligibility"
    }
]

CATEGORY_SEARCHES = [
    {
        "label": "Loan Exposure and Amount Limits",
        "query": "loan amount exposure limit income ratio repayment capacity NBFC lending limit borrower",
        "where": {"category": "nbfc_rules"}
    },
    {
        "label": "Digital Lending Rules",
        "query": "digital lending app borrower consent data collection chatbot loan platform DLA LSP",
        "where": {"category": "digital_lending"}
    },
    {
        "label": "Income and Employment Norms",
        "query": "self-employed salaried income proof ITR bank statement employment verification loan eligibility",
        "where": {"category": "nbfc_rules"}
    },
    {
        "label": "Credit and NPA Norms",
        "query": "individual borrower loan repayment overdue NPA 90 days default existing loans classification",
        "where": {"category": "credit_norms"}
    }
]

def retrieve_with_score(query, top_k=6):
    query_embedding = model.encode([query])[0].tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    chunks = []
    for doc, meta, distance in zip(
        results['documents'][0],
        results['metadatas'][0],
        results['distances'][0]
    ):
        score = round(1 - distance, 3)
        chunks.append({
            'text': doc,
            'source': meta['source'],
            'category': meta['category'],
            'score': score
        })
    good_chunks = [c for c in chunks if c['score'] > 0.3]
    return good_chunks[:3]

def retrieve_by_category():
    all_chunks = []
    for search in CATEGORY_SEARCHES:
        query_embedding = model.encode([search["query"]])[0].tolist()
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=2,
            where=search["where"]
        )
        for doc, meta, distance in zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0]
        ):
            all_chunks.append({
                'text': doc,
                'source': meta['source'],
                'category': meta['category'],
                'label': search['label'],
                'score': round(1 - distance, 3)
            })
    return all_chunks

def print_results(label, chunks):
    print(f"\n{'='*60}")
    print(f"QUERY: {label}")
    print(f"{'='*60}")
    if not chunks:
        print("No good chunks found (all scored below 0.3)")
        return
    for i, chunk in enumerate(chunks):
        print(f"\nResult {i+1}")
        print(f"  Source   : {chunk['source']}")
        print(f"  Category : {chunk['category']}")
        print(f"  Score    : {chunk['score']}  {'Good' if chunk['score'] > 0.5 else 'Weak'}")
        print(f"  Preview  : {chunk['text'][:250]}...")
        print(f"  {'-'*50}")

if __name__ == '__main__':
    print("\n========== TEST 1: UPDATED QUERIES ==========")
    for q in RETRIEVAL_QUERIES:
        chunks = retrieve_with_score(q["query"])
        print_results(q["label"], chunks)

    print("\n========== TEST 2: CATEGORY SEARCH ==========")
    category_chunks = retrieve_by_category()
    print_results("All Categories Combined", category_chunks)

    print("\nDONE. Score guide:")
    print("  Score > 0.5  → Good")
    print("  Score 0.3-0.5 → Acceptable")
    print("  Score < 0.3  → Poor")