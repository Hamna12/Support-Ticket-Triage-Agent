import re

MIN_RETRIEVAL_SCORE = 0.2

_HIGH_RISK_PATTERNS = {
    r"\blost access\b": "High-risk keyword detected: 'lost access'",
    r"\bstolen\b": "High-risk keyword detected: 'stolen'",
    r"\bdata breach\b": "High-risk keyword detected: 'data breach'",
    r"\bsecurity vulnerability\b": "High-risk keyword detected: 'security vulnerability'",
    r"\bban\b": "High-risk keyword detected: 'ban'",
    r"\brefund\b": "High-risk keyword detected: 'refund'",
}

_REQUEST_TYPE_KEYWORDS = [
    ("invalid", ["delete all files", "wrong", "fraud", "scam", "spam", "unauthorised", "unauthorized"]),
    ("feature_request", ["feature", "request", "support us", "process", "setup", "configure", "enable", "add"]),
    ("bug", ["not working", "issue", "error", "failed", "cannot", "unable", "stopped", "blocked", "dispute", "rejected"]),
]

def _keyword_escalate(text: str) -> str | None:
    text = text.lower()
    for pattern, reason in _HIGH_RISK_PATTERNS.items():
        if re.search(pattern, text):
            return reason
    return None

def _classify_request_type(text: str) -> str:
    text = text.lower()
    for request_type, keywords in _REQUEST_TYPE_KEYWORDS:
        if any(keyword in text for keyword in keywords):
            return request_type
    return "product_issue"

def _choose_product_area(company: str, context: str) -> str:
    company = (company or "").strip().lower()
    if "claude" in company:
        return "Claude Support"
    if "hackerrank" in company:
        return "HackerRank Support"
    if "visa" in company:
        return "Visa Support"
    if "visa" in (context or "").lower():
        return "Visa Support"
    if "claude" in (context or "").lower():
        return "Claude Support"
    if "hackerrank" in (context or "").lower() or "assessment" in (context or "").lower():
        return "HackerRank Support"
    return "General Support"

def triage_ticket(
    issue: str,
    subject: str,
    company: str,
    context: str,
    sources: list[str] | None,
    retrieval_score: float,
    client,
    force_escalate_reason: str = None,
) -> dict:
    source_label = "support documentation"
    if sources:
        first = sources[0]
        if isinstance(first, dict):
            source_label = first.get("source") or first.get("title") or str(first)
        else:
            source_label = str(first)

    if force_escalate_reason:
        return {
            "status": "escalated",
            "product_area": _choose_product_area(company, context),
            "response": "Unable to process automatically. Routing to support team.",
            "justification": force_escalate_reason,
            "request_type": "product_issue",
        }

    request_type = _classify_request_type(f"{subject} {issue}")
    product_area = _choose_product_area(company, context)

    if retrieval_score < MIN_RETRIEVAL_SCORE or not context:
        return {
            "status": "escalated",
            "product_area": product_area,
            "response": "Unable to process automatically. Routing to support team.",
            "justification": (
                "No relevant documentation found in the support corpus for this issue. "
                "Routing to human review."
            ),
            "request_type": request_type,
        }

    return {
        "status": "replied",
        "product_area": product_area,
        "response": (
            f"Relevant documentation was found in {source_label}. "
            "Handle this ticket using the retrieved knowledge base content."
        ),
        "justification": (
            f"Retrieved relevant support content from {source_label} that matches the issue."
        ),
        "request_type": request_type,
    }