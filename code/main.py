#!/usr/bin/env python3
"""
main.py — Multi-Domain Support Triage Agent
==========================================
Terminal-based agent that triages support tickets across
HackerRank, Claude, and Visa India using the local corpus in data/.

Usage:
    # Standard run (reads support_tickets/support_tickets.csv)
    python code/main.py

    # Custom paths
    python code/main.py --input support_tickets/support_tickets.csv \
                        --output support_tickets/output.csv \
                        --data data/

    # Refresh corpus index (always rebuilds TF-IDF)
    python code/main.py --rebuild-index

    # Single-ticket test
    python code/main.py --ticket "How do I reset my HackerRank password?"

    # Interactive mode
    python code/main.py --interactive

Environment:
    HF_TOKEN  — required for Hugging Face inference
"""

import os
import sys
import csv
import time
import argparse
import datetime
from pathlib import Path
from dotenv import load_dotenv

# ── Path setup ───────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent  # .../hackerrank-orchestrate-may26/
CODE_DIR  = REPO_ROOT / "code"
DATA_DIR  = REPO_ROOT / "data"

# Load environment variables
load_dotenv()
TICKETS_DIR = REPO_ROOT / "support_tickets"

sys.path.insert(0, str(CODE_DIR))

from corpus_loader import load_corpus, chunk_documents
from retriever import Retriever
from triage import (
    triage_ticket, 
    _keyword_escalate,
    MIN_RETRIEVAL_SCORE,
)

# ── Log path (matches AGENTS.md spec) ────────────────────────────────────────
LOG_DIR  = Path.home() / "hackerrank_orchestrate"
LOG_FILE = LOG_DIR / "log.txt"

# ── Output schema ─────────────────────────────────────────────────────────────
OUTPUT_FIELDS = ["status", "product_area", "response", "justification", "request_type"]
INPUT_FIELDS  = ["issue", "subject", "company"]


# ═══════════════════════════════════════════════════════════════════════════════
# Logging
# ═══════════════════════════════════════════════════════════════════════════════

def _log(msg: str, also_print: bool = True):
    """Write to log.txt and optionally print to stdout."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    if also_print:
        print(line)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _log_ticket(row_num: int, row: dict, result: dict):
    """Append detailed ticket log entry."""
    sep = "─" * 70
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"\n{sep}\n")
        f.write(f"ROW {row_num}\n")
        f.write(f"  company : {row.get('company', '')}\n")
        f.write(f"  subject : {row.get('subject', '')}\n")
        f.write(f"  issue   : {row.get('issue', '')[:200]}\n")
        f.write(f"  → status       : {result['status']}\n")
        f.write(f"  → product_area : {result['product_area']}\n")
        f.write(f"  → request_type : {result['request_type']}\n")
        f.write(f"  → justification: {result['justification']}\n")
        f.write(f"  → response     : {result['response'][:300]}\n")
        f.write(f"{sep}\n")


def _init_log():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write("\n" + "═" * 70 + "\n")
        f.write(f"SUPPORT TRIAGE AGENT — SESSION START\n")
        f.write(f"Time: {datetime.datetime.now().isoformat()}\n")
        f.write("═" * 70 + "\n")


# ═══════════════════════════════════════════════════════════════════════════════
# CSV helpers
# ═══════════════════════════════════════════════════════════════════════════════

def load_tickets(csv_path: Path) -> list[dict]:
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if not any((cell or "").strip() for cell in row.values()):
                continue
            norm = {k.strip().lower(): (v or "").strip() for k, v in row.items()}
            rows.append({
                "issue":   norm.get("issue", norm.get("body", norm.get("text", ""))),
                "subject": norm.get("subject", norm.get("title", "")),
                "company": norm.get("company", norm.get("domain", "None")),
                "_row":    i + 2,
            })
    return rows


def write_output(results: list[dict], output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    _log(f"Output written → {output_path}  ({len(results)} rows)")


# ═══════════════════════════════════════════════════════════════════════════════
# Core pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def process_row(
    row: dict,
    retriever: Retriever,
    client, 
) -> dict:
    """
    Full pipeline for a single ticket row.
    Returns output dict with all 5 required fields.
    """
    issue   = row.get("issue", "").strip()
    subject = row.get("subject", "").strip()
    company = row.get("company", "None").strip()

    # ── Stage 1: Keyword-based escalation (fast, no API call) ────────────────
    combined_text = f"{subject} {issue}"
    kw_reason = _keyword_escalate(combined_text)

    # ── Stage 2: Retrieve relevant corpus chunks ──────────────────────────────
    domain_filter = company if company.lower() not in ("none", "") else None
    context, sources, best_score = retriever.build_context(
        query=f"{subject} {issue}",
        top_k=5,
        domain_filter=domain_filter,
    )

    # ── Stage 3: Escalate if no corpus evidence ───────────────────────────────
    force_reason = None
    if kw_reason:
        force_reason = kw_reason
    elif best_score < MIN_RETRIEVAL_SCORE and not context:
        force_reason = (
            "No relevant documentation found in the support corpus for this issue. "
            "Routing to human agent for manual review."
        )

    # ── Stage 4: Generate structured triage output ────────────────────────────
    result = triage_ticket(
        issue=issue,
        subject=subject,
        company=company,
        context=context,
        sources=sources,
        retrieval_score=best_score,
        client=client,
        force_escalate_reason=force_reason,
    )

    _log_ticket(row.get("_row", "?"), row, result)
    return result


def run_batch(
    input_csv: Path,
    output_csv: Path,
    retriever: Retriever,
    client,
):
    """Process all tickets in input_csv and write output_csv."""
    tickets = load_tickets(input_csv)
    _log(f"Loaded {len(tickets)} tickets from {input_csv}")

    results = []
    escalated = 0
    replied   = 0

    for i, row in enumerate(tickets, 1):
        _log(f"[{i:3}/{len(tickets)}] company={row['company']!r:12} | {row['issue'][:60]!r}")
        try:
            result = process_row(row, retriever, client)
        except Exception as e:
            _log(f"  ERROR on row {i}: {e}")
            result = {
                "status": "escalated",
                "product_area": "General Support",
                "response": "Unable to process automatically. Routing to support team.",
                "justification": f"Processing error: {e}",
                "request_type": "product_issue",
            }

        results.append(result)
        if result["status"] == "escalated":
            escalated += 1
        else:
            replied += 1

        # Small delay to respect API rate limits
        time.sleep(0.3)

    write_output(results, output_csv)
    _log(f"\nSUMMARY: {len(tickets)} tickets | replied={replied} | escalated={escalated}")
    _log(f"Log: {LOG_FILE}")


def run_interactive(retriever: Retriever, client):
    """Interactive single-ticket testing mode."""
    print("\n" + "="*60)
    print("Support Triage Agent — Interactive Mode")
    print("Type 'exit' to quit. Press Enter twice to submit.\n")

    n = 1
    while True:
        print(f"\n[Ticket {n}]")
        company = input("  Company (HackerRank/Claude/Visa/None): ").strip() or "None"
        subject = input("  Subject: ").strip()
        print("  Issue (blank line to submit):")
        lines = []
        while True:
            line = input()
            if line.lower() == "exit":
                print("Goodbye!")
                return
            if not line and lines:
                break
            lines.append(line)

        issue = "\n".join(lines).strip()
        if not issue:
            continue

        row = {"issue": issue, "subject": subject, "company": company, "_row": f"i{n}"}
        result = process_row(row, retriever, client)

        print(f"\n  status       : {result['status']}")
        print(f"  product_area : {result['product_area']}")
        print(f"  request_type : {result['request_type']}")
        print(f"  justification: {result['justification']}")
        print(f"\n  response:\n  {result['response']}\n")
        n += 1



def main():
    parser = argparse.ArgumentParser(description="Multi-Domain Support Triage Agent")
    parser.add_argument("--input",  default=str(TICKETS_DIR / "support_tickets.csv"))
    parser.add_argument("--output", default=str(TICKETS_DIR / "output.csv"))
    parser.add_argument("--data",   default=str(DATA_DIR))
    parser.add_argument("--ticket", help="Triage a single ticket from CLI")
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()

    _init_log()
    _log("Agent starting...")

    # Deterministic triage mode no longer requires an external HF client
    client = None
    _log("Deterministic triage mode active; no external model client required.")

    # ── Load corpus from data/ ────────────────────────────────────────────────
    _log(f"Loading corpus from {args.data} ...")
    documents = load_corpus(args.data)
    if not documents:
        _log("ERROR: No documents loaded. Check that data/ contains subdirectories.")
        sys.exit(1)
    chunks = chunk_documents(documents)
    _log(f"Corpus: {len(documents)} docs → {len(chunks)} chunks")

    # ── Build TF-IDF retrieval index ──────────────────────────────────────────
    retriever = Retriever(chunks)

    # ── Dispatch ────────────────────────────────────────────────────────────
    if args.ticket:
        row = {"issue": args.ticket, "subject": "", "company": "None", "_row": "cli"}
        result = process_row(row, retriever, client)
        print(f"\nstatus       : {result['status']}")
        print(f"product_area : {result['product_area']}")
        print(f"request_type : {result['request_type']}")
        print(f"justification: {result['justification']}")
        print(f"\nresponse:\n{result['response']}")
        return

    if args.interactive:
        run_interactive(retriever, client)
        return

    # ── Batch mode ────────────────────────────────────────────────────────────
    input_path  = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        _log(f"ERROR: Input file not found: {input_path}")
        _log("Make sure support_tickets/support_tickets.csv exists.")
        sys.exit(1)

    run_batch(input_path, output_path, retriever, client)
    _log("Done.")

if __name__ == "__main__":
    main()