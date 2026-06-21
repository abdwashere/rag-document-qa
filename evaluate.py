import json
import re
from rag_pipeline import load_vector_store, get_llm_client, query_rag, ask_llm

# Test set — just questions now, no fragile keyword matching needed.
TEST_SET = [
    {"question": "why does resistance of a conductor rise with temperature?"},
    {"question": "what is Ohm's law?"},
    {"question": "what is the photoelectric effect?"},
    {"question": "what are Newton's laws of motion?"},
    {"question": "what is the dual nature of light?"},
    {"question": "what is the difference between AC and DC current?"},
    {"question": "what is radioactivity?"},
    {"question": "what is the work-energy theorem?"},
]


JUDGE_PROMPT = """You are grading a RAG (Retrieval-Augmented Generation) system's answer.

Question: {question}

Context that was retrieved and given to the system:
{context}

System's answer:
{answer}

Grade the answer on a scale of 0-100 based on:
- Is it factually correct given the context?
- Does it actually answer the question (not just related info)?
- Is it appropriately grounded in the context (not hallucinating beyond it)?

A correct, concise, well-grounded answer should score 80-100 even if short.
A partially correct or vague answer should score 40-70.
A wrong or unhelpful answer (including unnecessary "I don't know" when context clearly has the answer) should score 0-30.

Respond in EXACTLY this format, nothing else:
SCORE: <number>
REASON: <one short sentence>
"""


def judge_answer(client, question, context, answer):
    prompt = JUDGE_PROMPT.format(question=question, context=context, answer=answer)
    judgment = ask_llm(client, prompt, max_tokens=80)

    score_match  = re.search(r"SCORE:\s*(\d+)", judgment)
    reason_match = re.search(r"REASON:\s*(.+)", judgment)

    score  = int(score_match.group(1)) if score_match else 0
    reason = reason_match.group(1).strip() if reason_match else "Could not parse judgment"

    return score, reason


def evaluate():
    print("Loading vector store and LLM client...")
    vector_db = load_vector_store()
    client    = get_llm_client()

    results = []
    for item in TEST_SET:
        question = item["question"]
        result   = query_rag(vector_db, client, question, use_cache=False)  # fresh answers, no cache

        score, reason = judge_answer(client, question, result["context_used"], result["answer"])

        results.append({
            "question": question,
            "answer": result["answer"],
            "score": score,
            "judge_reason": reason,
        })

        status = "✅" if score >= 70 else ("⚠️" if score >= 40 else "❌")
        print(f"\n{status} Q: {question}")
        print(f"   Score: {score}/100 — {reason}")
        print(f"   A: {result['answer'][:150]}...")

    avg_score = sum(r["score"] for r in results) / len(results)

    print(f"\n{'='*50}")
    print(f"📊 LLM-judged RAG accuracy: {avg_score:.1f}/100")
    print(f"{'='*50}")

    with open("monitoring/eval_results.json", "w") as f:
        json.dump({"avg_score": avg_score, "results": results}, f, indent=2)

    return avg_score


if __name__ == "__main__":
    evaluate()