"""Run python evaluation.py; synthetic smoke benchmark, not a production evaluation."""
import json
import time
from app import InMemoryRetriever, Guardrail, load_demo_documents

def evaluate():
    retriever = InMemoryRetriever(load_demo_documents())
    cases = [
        ("remote work policy", "hr", "hr_remote_work_policy"),
        ("finance approval thresholds", "finance", "finance_approval_policy"),
        ("access requests workflow", "it", "it_access_runbook"),
        ("contract access", "legal", "legal_contract_policy"),
    ]
    rr, recall, precision, elapsed = [], [], [], []
    for q, dept, expected in cases:
        start = time.perf_counter()
        chunks = retriever.search(q, dept, top_k=3)
        elapsed.append((time.perf_counter()-start)*1000)
        ids = [c.doc_id for c in chunks]
        hit = expected in ids
        rr.append(1/(ids.index(expected)+1) if hit else 0)
        recall.append(int(hit))
        precision.append(int(hit)/3)
        assert hit, (q, ids)
        assert all(c.department == dept or dept in c.access_tags for c in chunks)
    assert not retriever.search("xylophone", "hr")
    chunks = retriever.search("remote work", "hr")
    assert not Guardrail.validate("[Source: invented, p.3]", chunks)
    assert Guardrail.validate("[Source: hr_remote_work_policy, p.3]", chunks)
    return {"dataset":"four bundled synthetic documents; four queries", "recall_at_3":sum(recall)/len(recall), "precision_at_3":sum(precision)/len(precision), "mrr":sum(rr)/len(rr), "mean_retrieval_ms":sum(elapsed)/len(elapsed), "scope":"retrieval only; not generation faithfulness"}

if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
