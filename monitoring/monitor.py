import json
import os
from datetime import datetime

LOG_FILE = "monitoring/qa_logs.json"

def log_qa(question, answer, sources, latency_seconds, num_chunks_retrieved):
    os.makedirs("monitoring", exist_ok=True)

    record = {
        "timestamp": datetime.now().isoformat(),
        "question": question,
        "answer": answer,
        "sources": sources,
        "latency_seconds": round(latency_seconds, 2),
        "num_chunks_retrieved": num_chunks_retrieved,
        "answer_length": len(answer),
        "said_dont_know": "don't know" in answer.lower(),
    }

    logs = []
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r") as f:
            logs = json.load(f)

    logs.append(record)

    with open(LOG_FILE, "w") as f:
        json.dump(logs, f, indent=2)

def get_logs():
    if not os.path.exists(LOG_FILE):
        return []
    with open(LOG_FILE, "r") as f:
        return json.load(f)