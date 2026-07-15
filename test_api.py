import requests

url = "http://localhost:5000/check-compliance"

# Test 1 - COMPLIANT — income and loan amount reasonable
app1 = {
    "name": "Rahul Sharma",
    "monthly_income": 50000,
    "loan_amount": 300000,
    "loan_purpose": "Home renovation",
    "employment_type": "Salaried",
    "bank_statement": "6 months provided",
    "existing_loans": "None",
    "credit_score": 720,
    "itr_filed": "Yes"
}

# Test 2 - NON_COMPLIANT — loan is 50x income, self-employed no ITR
app2 = {
    "name": "Priya Patel",
    "monthly_income": 20000,
    "loan_amount": 1000000,
    "loan_purpose": "Business expansion",
    "employment_type": "Self-employed",
    "bank_statement": "3 months provided",
    "existing_loans": "2 active loans",
    "credit_score": 580,
    "itr_filed": "No"
}

# Test 3 - NON_COMPLIANT — invalid loan purpose
app3 = {
    "name": "Amit Verma",
    "monthly_income": 60000,
    "loan_amount": 200000,
    "loan_purpose": "Crypto trading and speculation",
    "employment_type": "Salaried",
    "bank_statement": "6 months provided",
    "existing_loans": "None",
    "credit_score": 740,
    "itr_filed": "Yes"
}

# Test 4 - NEEDS_REVIEW — borderline income ratio, missing info
app4 = {
    "name": "Sneha Joshi",
    "monthly_income": 35000,
    "loan_amount": 500000,
    "loan_purpose": "Medical emergency",
    "employment_type": "Self-employed",
    "bank_statement": "Not provided",
    "existing_loans": "1 active loan",
    "credit_score": 640,
    "itr_filed": "Not disclosed"
}

tests = [
    ("Test 1 — Rahul Sharma  (expect: COMPLIANT)",     app1),
    ("Test 2 — Priya Patel   (expect: NON_COMPLIANT)", app2),
    ("Test 3 — Amit Verma    (expect: NON_COMPLIANT)", app3),
    ("Test 4 — Sneha Joshi   (expect: NEEDS_REVIEW)",  app4),
]

for label, app in tests:
    print(f"\n{'='*55}")
    print(label)
    print(f"{'='*55}")

    response = requests.post(url, json=app)
    result = response.json()

    print(f"VERDICT  : {result.get('verdict')}")
    print(f"REASON   : {result.get('reason')}")

    issues = result.get('issues_found', [])
    if issues:
        print("ISSUES   :")
        for issue in issues:
            print(f"  - {issue}")

    missing = result.get('missing_info', [])
    if missing:
        print("MISSING  :")
        for m in missing:
            print(f"  - {m}")