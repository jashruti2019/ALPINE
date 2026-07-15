from flask import Flask, request, jsonify
from step5_rag_pipeline import check_compliance

app = Flask(__name__)


# ─────────────────────────────────────────
# MAIN ENDPOINT — n8n calls this
# ─────────────────────────────────────────
@app.route('/check-compliance', methods=['POST'])
def compliance_endpoint():

    data = request.get_json()

    if not data:
        return jsonify({
            'error': 'No data provided',
            'hint': 'Send a POST request with JSON body containing applicant details'
        }), 400

    # Updated required fields — RAG now checks loan validity
    # NOT document presence (that is Document Agent's job)
    required_fields = ['name', 'monthly_income', 'loan_amount', 'loan_purpose']
    missing_fields = [f for f in required_fields if f not in data]

    if missing_fields:
        return jsonify({
            'error': f'Missing required fields: {missing_fields}',
            'hint': 'Make sure to include name, monthly_income, loan_amount, loan_purpose at minimum'
        }), 400

    print(f"\nNew request received for: {data.get('name')}")
    result = check_compliance(data)
    print(f"Verdict: {result.get('verdict')}")

    return jsonify(result), 200


# ─────────────────────────────────────────
# HEALTH CHECK
# ─────────────────────────────────────────
@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'running',
        'module': 'Module 5 — RAG Compliance',
        'endpoints': {
            'compliance_check': 'POST /check-compliance',
            'health': 'GET /health'
        }
    }), 200


# ─────────────────────────────────────────
# RUN SERVER
# ─────────────────────────────────────────
if __name__ == '__main__':
    print("Starting Module 5 — Compliance API...")
    print("Health check : http://localhost:5000/health")
    print("Main endpoint: http://localhost:5000/check-compliance")
    app.run(debug=False, use_reloader=False, port=5000)