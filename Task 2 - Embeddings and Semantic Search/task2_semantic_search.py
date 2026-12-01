"""
Task 2 - Embeddings and Semantic Search
Install: pip install sentence-transformers numpy
Run: python task2_semantic_search.py
First run downloads the all-MiniLM-L6-v2 model.
"""
import re
import numpy as np
from sentence_transformers import SentenceTransformer

FAQS = [
    {"id": 1, "area": "IT", "question": "How do I reset my password if I cannot sign in?", "answer": "Use Forgot Password on the sign-in page and follow the email link."},
    {"id": 2, "area": "IT", "question": "What should I do when my account is locked after failed login attempts?", "answer": "Wait for the lock period or contact IT support to unlock the account."},
    {"id": 3, "area": "IT", "question": "How can I connect to the company VPN from home?", "answer": "Install the approved VPN client and sign in with company credentials."},
    {"id": 4, "area": "IT", "question": "Where can I report a laptop or software problem?", "answer": "Create an IT helpdesk ticket with the error and a screenshot."},
    {"id": 5, "area": "IT", "question": "How do I request access to a shared folder?", "answer": "Submit an access request to the folder owner and IT."},
    {"id": 6, "area": "HR", "question": "What are the rules for working from home?", "answer": "Follow the remote-work policy and obtain manager approval where required."},
    {"id": 7, "area": "HR", "question": "How do I apply for annual leave?", "answer": "Submit a leave request in the HR portal and wait for manager approval."},
    {"id": 8, "area": "HR", "question": "How can I update my emergency contact details?", "answer": "Edit personal information in the employee self-service portal."},
    {"id": 9, "area": "HR", "question": "Where can I find the employee attendance policy?", "answer": "The attendance policy is available in the HR policy handbook."},
    {"id": 10, "area": "Payroll", "question": "On which date is the monthly salary credited?", "answer": "Salary is normally credited on the last working day of each month."},
    {"id": 11, "area": "Payroll", "question": "Where can I download my payslip?", "answer": "Open the payroll section of the employee portal and select Payslips."},
    {"id": 12, "area": "Payroll", "question": "How do I report an incorrect deduction from my salary?", "answer": "Raise a payroll query with the payslip month and deduction details."},
]

def cosine_similarity(a, b):
    """Cosine similarity implemented with NumPy; supports two 1-D vectors."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0

def keyword_search(query, top_k=3):
    """Simple token-overlap baseline; returns FAQ records ranked by overlap."""
    q = set(re.findall(r"[a-z0-9]+", query.lower()))
    scored = []
    for faq in FAQS:
        words = set(re.findall(r"[a-z0-9]+", faq["question"].lower()))
        score = len(q & words) / max(len(q), 1)
        scored.append((score, faq))
    return [faq for score, faq in sorted(scored, key=lambda x: x[0], reverse=True)[:top_k]]

def build_embeddings(model):
    texts = [faq["question"] for faq in FAQS]
    return model.encode(texts, normalize_embeddings=False)

def semantic_search(query, top_k=3, model=None, faq_embeddings=None):
    if model is None or faq_embeddings is None:
        raise ValueError("Pass the loaded embedding model and precomputed FAQ embeddings.")
    q_vec = model.encode([query])[0]
    scores = [cosine_similarity(q_vec, doc_vec) for doc_vec in faq_embeddings]
    order = np.argsort(scores)[::-1][:top_k]
    return [(FAQS[i], float(scores[i])) for i in order]

def main():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    faq_embeddings = build_embeddings(model)
    queries = ["I cannot log in", "when is salary credited", "work from home rules"]
    print("QUERY | KEYWORD RESULT | SEMANTIC RESULT")
    for query in queries:
        kw = keyword_search(query, top_k=1)[0]
        sem, score = semantic_search(query, top_k=1, model=model, faq_embeddings=faq_embeddings)[0]
        print(f"{query} | {kw['question']} | {sem['question']} (cosine={score:.3f})")

    print("\nTwo cases where semantic search is useful:")
    print("1. 'I cannot log in' can retrieve the password-reset FAQ even though it does not use the exact phrase 'reset my password'.")
    print("2. 'work from home rules' can retrieve the remote-work policy FAQ because embeddings capture related meaning, not only exact word overlap.")
    print("\nTop 3 for each required query:")
    for query in queries:
        print(f"\n{query}")
        for faq, score in semantic_search(query, model=model, faq_embeddings=faq_embeddings):
            print(f"- [{faq['area']}] {faq['question']} (similarity={score:.3f})")

if __name__ == "__main__":
    main()
