"""A short plain-English note for the human reviewer, built from the SHAP reasons.

Kept separate from the decision on purpose: the note is written AFTER the model and
the decision rule have decided, from their outputs only, so it can never change the
decision. It is a fixed template (no LLM), so it cannot invent facts.
"""

from __future__ import annotations


def _duration(seconds: float) -> str:
    if seconds < 120:
        return f"{seconds:.0f} seconds"
    if seconds < 2 * 3600:
        return f"{seconds / 60:.0f} minutes"
    if seconds < 2 * 86400:
        return f"{seconds / 3600:.1f} hours"
    return f"{seconds / 86400:.0f} days"


def format_value(feature: str, value) -> str:
    if value is None:
        return "missing"
    if isinstance(value, str):
        return value
    if feature.endswith("_new") or feature in {"email_match", "has_identity"}:
        return "yes" if value >= 0.5 else "no"
    if "_secs_since_prev" in feature:
        return _duration(value)
    if "_amt_ratio_" in feature:
        return f"{value:.1f}x the usual amount"
    if "_cnt_" in feature:
        return f"{value:.0f}"
    if feature == "TransactionAmt" or "_amt_mean_" in feature:
        return f"${value:,.2f}"
    if feature == "amt_log":
        return "see amount"
    return f"{value:g}"


def reviewer_note(result: dict, amount_usd: float, usd_to_inr: float) -> str:
    p = result["fraud_probability"]
    lines = [
        f"Fraud probability {p:.1%} for a ${amount_usd:,.2f} (about ₹{amount_usd * usd_to_inr:,.0f}) "
        f"transaction. Decision: {result['decision'].upper()} ({result['decision_rule']}: "
        f"{result['decision_detail']}).",
    ]
    if result["top_reasons"]:
        lines.append("What pushed the score up most:")
        for r in result["top_reasons"]:
            lines.append(f"- {r['description']}: {format_value(r['feature'], r['value'])}")
    else:
        lines.append("No feature pushed this score above the model's baseline.")
    if any(r["feature"][:1] in {"C", "D", "V"} or r["feature"].startswith("id_")
           for r in result["top_reasons"]):
        lines.append("Some reasons are masked features whose exact meaning is not published; "
                     "check the card's recent history before deciding.")
    return "\n".join(lines)
