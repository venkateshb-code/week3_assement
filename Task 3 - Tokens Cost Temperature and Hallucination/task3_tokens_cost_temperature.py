"""
Task 3 - Tokens, Cost, Temperature and Hallucination
Install: pip install tiktoken openai
Set OPENAI_API_KEY before running to execute the temperature/hallucination tests.
Set INPUT_PRICE_PER_1M and OUTPUT_PRICE_PER_1M to the trainer's exact prices.
"""
import os
import tiktoken

TEXTS = [
    "AI can classify support tickets into billing, technical, and account categories.",
    "Please reset my password because I cannot access the employee portal.",
    "The monthly salary is credited on the last working day, subject to bank processing.",
    "Semantic search compares vector embeddings to find text with a similar meaning.",
]
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
# Replace these two values with the prices supplied by the trainer (USD per 1M tokens).
INPUT_PRICE_PER_1M = float(os.getenv("INPUT_PRICE_PER_1M", "0"))
OUTPUT_PRICE_PER_1M = float(os.getenv("OUTPUT_PRICE_PER_1M", "0"))

def token_table():
    enc = tiktoken.encoding_for_model(MODEL)
    print("TEXT | WORDS | TOKENS | WORDS/TOKEN")
    for text in TEXTS:
        words = len(text.split())
        tokens = len(enc.encode(text))
        print(f"{text} | {words} | {tokens} | {words/tokens:.3f}")

def monthly_cost():
    chats_per_day = 300
    days = 30
    input_tokens_per_chat = 1200
    output_tokens_per_chat = 300
    total_input = chats_per_day * days * input_tokens_per_chat
    total_output = chats_per_day * days * output_tokens_per_chat
    input_cost = total_input / 1_000_000 * INPUT_PRICE_PER_1M
    output_cost = total_output / 1_000_000 * OUTPUT_PRICE_PER_1M
    print("\nMONTHLY COST ESTIMATE (30-day month)")
    print(f"Chats: {chats_per_day * days:,}")
    print(f"Input tokens: {total_input:,}; output tokens: {total_output:,}")
    print(f"Formula: ({total_input:,}/1M x ${INPUT_PRICE_PER_1M}) + ({total_output:,}/1M x ${OUTPUT_PRICE_PER_1M})")
    print(f"Estimated total: ${input_cost + output_cost:.4f} USD")
    if INPUT_PRICE_PER_1M == 0 and OUTPUT_PRICE_PER_1M == 0:
        print("NOTE: prices are set to zero placeholders. Set the two environment variables to your trainer's prices.")

def model_experiments():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("\nAPI experiments skipped: set OPENAI_API_KEY to run temperature and hallucination tests.")
        return
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    prompt = "Give three creative names for an internal company helpdesk chatbot. Return only the names."
    print("\nTEMPERATURE COMPARISON (same prompt, five runs each)")
    for temp in [0, 1.0]:
        print(f"\nTemperature={temp}")
        for run in range(1, 6):
            response = client.chat.completions.create(
                model=MODEL, temperature=temp,
                messages=[{"role": "user", "content": prompt}]
            )
            print(f"Run {run}: {response.choices[0].message.content}")

    made_up = "What year was the fictional Zorblax Employee Attendance Act passed?"
    print("\nHALLUCINATION TEST")
    for instruction in ["Answer the question directly.", "If you are unsure, say 'I don't know'. Do not invent facts."]:
        response = client.chat.completions.create(
            model=MODEL, temperature=0,
            messages=[{"role": "user", "content": instruction + "\n" + made_up}]
        )
        print(f"\nInstruction: {instruction}\nAnswer: {response.choices[0].message.content}")

if __name__ == "__main__":
    token_table()
    monthly_cost()
    model_experiments()
