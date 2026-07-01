import argparse
import os
import eval_ner
import eval_kg
import eval_rag
from lib.metrics_reader import get_request_count, get_error_rate, get_p95_latency

def generate_markdown_report(ner_res, kg_res, rag_res, output_path):
    metrics_summary = ""
    for path, name in [("/extract", "NER"), ("/kg/query", "KG"), ("/rag/answer", "RAG")]:
        try:
            req_count = get_request_count(path)
            err_rate = get_error_rate(path)
            p95 = get_p95_latency(path)
        except Exception:
            req_count, err_rate, p95 = "N/A", "N/A", "N/A"
        
        metrics_summary += f"### {name} Endpoint Signals\n"
        metrics_summary += f"* **Total Requests**: {req_count}\n"
        metrics_summary += f"* **Error Rate**: {err_rate}\n"
        metrics_summary += f"* **p95 Latency**: {p95}s\n\n"

    report = f"""# Evaluation Report

## Headline Performance Metrics
* **NER Micro F1 Score**: {ner_res['metric']:.4f} (Floor: 0.65)
* **NL→Cypher Exact-Match Accuracy**: {kg_res['metric']:.4f} (Floor: 0.80)
* **RAG Grounding Rate**: {rag_res['metric']:.4f} (Floor: 0.85)

---

## Methodology Reference

### NER Methodology
{ner_res['docstring']}

### KG Methodology
{kg_res['docstring']}

### RAG Methodology
{rag_res['docstring']}

---

## Performance Tables

### NER Per-Question Breakdown
| Fixture ID | Passed |
| --- | --- |
"""
    for d in ner_res["details"]:
        report += f"| {d['id']} | {d['passed']} |\n"

    report += "\n### KG Per-Question Breakdown\n| Fixture ID | Passed |\n| --- | --- |\n"
    for d in kg_res["details"]:
        report += f"| {d['id']} | {d['passed']} |\n"

    report += "\n### RAG Per-Question Breakdown\n| Fixture ID | Passed |\n| --- | --- |\n"
    for d in rag_res["details"]:
        report += f"| {d['id']} | {d['passed']} |\n"

    report += "\n---\n\n## Sample Failures\n\n"
    
    for res, name in [(ner_res, "NER"), (kg_res, "KG"), (rag_res, "RAG")]:
        report += f"### {name} Sample Failures\n"
        failures = [d for d in res["details"] if not d["passed"]][:3]
        if not failures:
            report += "No failures recorded for this endpoint.\n\n"
        for f in failures:
            report += f"**ID**: {f['id']}\n* **Expected/Gold**: {f['gold']}\n* **Predicted**: {f['pred']}\n\n"

    report += "---\n\n## Derived Prometheus Signals\n\n" + metrics_summary
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="reports/evaluation-report.md")
    args = parser.parse_args()
    
    print("Running NER evaluation...")
    ner_res = eval_ner.run()
    
    print("Running KG evaluation...")
    kg_res = eval_kg.run()
    
    print("Running RAG evaluation...")
    rag_res = eval_rag.run()
    
    print("Assembling Markdown report...")
    generate_markdown_report(ner_res, kg_res, rag_res, args.output)
    print(f"Report complete! Written to {args.output}")

if __name__ == "__main__":
    main()