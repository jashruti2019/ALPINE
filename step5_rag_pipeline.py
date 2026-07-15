from dotenv import load_dotenv
load_dotenv()
from sentence_transformers import SentenceTransformer
import chromadb
from groq import Groq
import os
import json

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────
GROQ_API_KEY = os.environ.get('GROQ_API_KEY', 'your_key_here')
DB_PATH = './chroma_db'
COLLECTION_NAME = 'rbi_compliance'

# ─────────────────────────────────────────
# INITIALIZE
# ─────────────────────────────────────────
print("Loading embedding model...")
embedding_model = SentenceTransformer('BAAI/bge-small-en-v1.5')

print("Connecting to ChromaDB...")
chroma_client = chromadb.PersistentClient(path=DB_PATH)
collection = chroma_client.get_collection(COLLECTION_NAME)

print("Connecting to Groq...")
groq_client = Groq(api_key=GROQ_API_KEY)

print("All systems ready.\n")


# ─────────────────────────────────────────
# CATEGORY SEARCH
# RAG's job in this system:
# Document agent already checks if docs are present and genuine
# CIBIL already fetches credit score
# RAG checks: loan amount limits, loan purpose, digital lending
# consent rules, income norms, pricing rules
# ─────────────────────────────────────────
CATEGORY_SEARCHES = [
    {
        "label": "Loan Exposure and Amount Limits",
        "query": "loan amount exposure limit income ratio repayment capacity NBFC lending limit borrower",
        "where": {"category": "nbfc_rules"},
        "n_results": 2
    },
    {
        "label": "Digital Lending Consent Rules",
        "query": "digital lending app borrower consent data collection chatbot loan platform DLA LSP disclosure",
        "where": {"category": "digital_lending"},
        "n_results": 2
    },
    {
        "label": "Income and Employment Norms",
        "query": "self-employed salaried income proof ITR bank statement employment verification loan eligibility",
        "where": {"category": "nbfc_rules"},
        "n_results": 2
    },
    {
        "label": "Credit and NPA Norms",
        "query": "individual borrower loan repayment overdue NPA 90 days default classification existing loans",
        "where": {"category": "credit_norms"},
        "n_results": 2
    }
]


def retrieve_rules(application):
    all_chunks = []

    for search in CATEGORY_SEARCHES:
        query_embedding = embedding_model.encode([search["query"]])[0].tolist()

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=search["n_results"],
            where=search["where"]
        )

        for doc, meta, distance in zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0]
        ):
            score = round(1 - distance, 3)
            if score > 0.3:
                all_chunks.append({
                    'text': doc,
                    'source': meta['source'],
                    'category': meta['category'],
                    'label': search['label'],
                    'score': score
                })

    return all_chunks


def format_context(chunks):
    context = ""
    for i, chunk in enumerate(chunks):
        context += f"[Rule {i+1} — {chunk['label']} | Source: {chunk['source']}]\n"
        context += chunk['text'].strip() + "\n\n"
    return context


# ─────────────────────────────────────────
# SYSTEM PROMPT
# Updated to reflect RAG's actual role:
# Documents already verified by Document Agent
# Credit score already fetched by CIBIL Agent
# RAG checks legal validity of the loan itself
# ─────────────────────────────────────────
SYSTEM_PROMPT = """You are a compliance officer for an Indian NBFC (Non-Banking Financial Company).

IMPORTANT CONTEXT ABOUT THIS SYSTEM:
- The applicant's documents (PAN, Aadhaar) have ALREADY been verified as genuine by a Document Verification Agent before reaching you.
- The applicant's CIBIL credit score has ALREADY been fetched by a CIBIL Agent.
- Your job is NOT to check if documents are present — that is already done.

YOUR SPECIFIC JOB is to check whether the LOAN ITSELF is legally valid under RBI regulations:
1. Is the loan amount within acceptable limits relative to income?
2. Is the loan purpose acceptable under NBFC guidelines?
3. Does the digital lending process follow RBI consent and disclosure rules?
4. Does a self-employed applicant meet income proof norms?
5. Are there concerns about existing loans and repayment capacity?
6. Does the loan structure follow RBI exposure limit norms?

STRICT RULES:
1. ONLY use the regulatory context provided to make your decision.
2. Do NOT flag missing PAN or Aadhaar — that is handled by a previous agent.
3. Do NOT use any external knowledge or assumptions.
4. Always give a clear verdict — never be vague.

You must respond ONLY in this exact JSON format, nothing else:
{
  "verdict": "COMPLIANT" or "NON_COMPLIANT" or "NEEDS_REVIEW",
  "reason": "Clear explanation in simple English, 2-3 sentences",
  "issues_found": ["List each specific problem found, empty list if none"],
  "rules_applied": ["List the specific rule or source you used"],
  "missing_info": ["Any financial information needed to make the decision"]
}

Verdict definitions:
- COMPLIANT: Loan structure and purpose meets RBI/NBFC regulations
- NON_COMPLIANT: Loan clearly violates RBI rules (amount too high, invalid purpose, etc.)
- NEEDS_REVIEW: Financial information is unclear or borderline — needs human officer review
"""


def build_user_prompt(application, context):
    return f"""Loan Application Details:
- Applicant Name      : {application.get('name', 'Not provided')}
- Monthly Income      : Rs {application.get('monthly_income', 'Not provided')}
- Loan Amount Asked   : Rs {application.get('loan_amount', 'Not provided')}
- Loan Purpose        : {application.get('loan_purpose', 'Not provided')}
- Employment Type     : {application.get('employment_type', 'Not provided')}
- Bank Statement      : {application.get('bank_statement', 'Not provided')}
- Existing Loans      : {application.get('existing_loans', 'Not provided')}
- CIBIL Score         : {application.get('credit_score', 'Not provided')}
- ITR Filed           : {application.get('itr_filed', 'Not provided')}

NOTE: Documents (PAN, Aadhaar) have already been verified as genuine by the Document Verification Agent. Do not flag document presence as an issue.

Relevant RBI Regulations (use ONLY these to decide):
{context}

Based ONLY on the above regulations, check whether this loan is legally valid.
Return your response as JSON only. No extra text before or after the JSON."""


def check_compliance(application):
    print(f"  Retrieving rules for: {application.get('name', 'Unknown')}...")
    chunks = retrieve_rules(application)
    print(f"  Retrieved {len(chunks)} relevant chunks")

    context = format_context(chunks)
    user_prompt = build_user_prompt(application, context)

    print(f"  Calling LLM...")
    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_prompt}
        ],
        temperature=0.1,
        max_tokens=1000
    )

    raw_response = response.choices[0].message.content.strip()

    try:
        clean = raw_response.replace("```json", "").replace("```", "").strip()
        result = json.loads(clean)
    except json.JSONDecodeError:
        result = {
            "verdict": "ERROR",
            "reason": "LLM did not return valid JSON.",
            "issues_found": [],
            "rules_applied": [],
            "missing_info": [],
            "raw_response": raw_response[:300]
        }

    result['retrieved_sources'] = [
        {"source": c['source'], "score": c['score']} for c in chunks
    ]

    return result


# ─────────────────────────────────────────
# TEST CASES
# Updated to reflect real RAG role:
# All applicants have docs verified already
# RAG now catches loan amount issues, purpose
# issues, income norms, existing loan burden
# ─────────────────────────────────────────
if __name__ == '__main__':

    # Test 1: COMPLIANT — everything reasonable
    app1 = {
        "name": "Rahul Sharma",
        "monthly_income": 50000,
        "loan_amount": 300000,       # 6x income — reasonable
        "loan_purpose": "Home renovation",
        "employment_type": "Salaried",
        "bank_statement": "6 months provided",
        "existing_loans": "None",
        "credit_score": 720,
        "itr_filed": "Yes"
    }

    # Test 2: NON_COMPLIANT — loan amount is 50x income
    app2 = {
        "name": "Priya Patel",
        "monthly_income": 20000,
        "loan_amount": 1000000,      # 50x income — excessive
        "loan_purpose": "Business expansion",
        "employment_type": "Self-employed",
        "bank_statement": "3 months provided",
        "existing_loans": "2 active loans",
        "credit_score": 580,
        "itr_filed": "No"            # self-employed with no ITR
    }

    # Test 3: NON_COMPLIANT — invalid loan purpose
    app3 = {
        "name": "Amit Verma",
        "monthly_income": 60000,
        "loan_amount": 200000,
        "loan_purpose": "Crypto trading and speculation",  # not allowed
        "employment_type": "Salaried",
        "bank_statement": "6 months provided",
        "existing_loans": "None",
        "credit_score": 740,
        "itr_filed": "Yes"
    }

    # Test 4: NEEDS_REVIEW — borderline case
    app4 = {
        "name": "Sneha Joshi",
        "monthly_income": 35000,
        "loan_amount": 500000,       # ~14x income — borderline
        "loan_purpose": "Medical emergency",
        "employment_type": "Self-employed",
        "bank_statement": "Not provided",
        "existing_loans": "1 active loan",
        "credit_score": 640,
        "itr_filed": "Not disclosed"
    }

    test_cases = [
        ("Test 1 — Rahul Sharma  (expect: COMPLIANT)",     app1),
        ("Test 2 — Priya Patel   (expect: NON_COMPLIANT)", app2),
        ("Test 3 — Amit Verma    (expect: NON_COMPLIANT)", app3),
        ("Test 4 — Sneha Joshi   (expect: NEEDS_REVIEW)",  app4),
    ]

    for label, application in test_cases:
        print(f"\n{'='*60}")
        print(f"{label}")
        print(f"{'='*60}")

        result = check_compliance(application)

        print(f"\n  VERDICT  : {result.get('verdict')}")
        print(f"  REASON   : {result.get('reason')}")

        issues = result.get('issues_found', [])
        if issues:
            print(f"  ISSUES   :")
            for issue in issues:
                print(f"    - {issue}")

        rules = result.get('rules_applied', [])
        if rules:
            print(f"  RULES USED:")
            for rule in rules:
                print(f"    - {rule}")

        missing = result.get('missing_info', [])
        if missing:
            print(f"  MISSING  :")
            for m in missing:
                print(f"    - {m}")

        sources = result.get('retrieved_sources', [])
        print(f"  SOURCES  : {[s['source'] for s in sources]}")