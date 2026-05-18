# HackerRank Orchestrate — Code Quickstart

## What this agent does

This Python agent reads support tickets from `support_tickets/support_tickets.csv`, searches the local corpus in `data/`, and writes structured triage results to `support_tickets/output.csv`.

Each output row contains:
- `status`
- `product_area`
- `response`
- `justification`
- `request_type`

## Run

From repo root:

```bash
python3 main.py