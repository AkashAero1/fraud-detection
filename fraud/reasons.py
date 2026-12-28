"""Plain-English names for features, used in explanations and API responses."""

from __future__ import annotations

import re

_FIXED = {
    "TransactionAmt": "transaction amount (USD)",
    "amt_log": "transaction amount",
    "amt_cents": "cents part of the amount",
    "hour": "hour of day",
    "weekday": "day of week",
    "email_match": "purchaser and recipient email domains match",
    "ProductCD": "product code",
    "card1": "card identifier (card1)",
    "card2": "card info (card2)",
    "card3": "card info (card3)",
    "card4": "card network",
    "card5": "card info (card5)",
    "card6": "card type (debit/credit)",
    "addr1": "billing region",
    "addr2": "billing country",
    "dist1": "distance between addresses (dist1)",
    "dist2": "distance between addresses (dist2)",
    "P_emaildomain": "purchaser email domain",
    "R_emaildomain": "recipient email domain",
    "DeviceType": "device type (mobile/desktop)",
    "DeviceInfo": "device model / operating system",
    "has_identity": "device/network identity info present",
    "card1_email_new": "first time this card is seen with this email domain",
    "card1_addr_new": "first time this card is seen with this billing region",
}

_WINDOW_WORDS = {"1h": "past hour", "1d": "past day", "7d": "past 7 days", "30d": "past 30 days"}
_WHO = {"card1": "this card", "uid": "this user"}


def describe(feature: str) -> str:
    if feature in _FIXED:
        return _FIXED[feature]
    m = re.fullmatch(r"(card1|uid)_cnt_(\w+)", feature)
    if m:
        return f"number of earlier transactions by {_WHO[m[1]]} in the {_WINDOW_WORDS[m[2]]}"
    m = re.fullmatch(r"(card1|uid)_amt_mean_(\w+)", feature)
    if m:
        return f"average amount of {_WHO[m[1]]} over the {_WINDOW_WORDS[m[2]]}"
    m = re.fullmatch(r"(card1|uid)_amt_ratio_(\w+)", feature)
    if m:
        return f"amount compared with {_WHO[m[1]]}'s average over the {_WINDOW_WORDS[m[2]]}"
    m = re.fullmatch(r"(card1|uid)_secs_since_prev", feature)
    if m:
        return f"time since {_WHO[m[1]]}'s previous transaction"
    if re.fullmatch(r"C\d+", feature):
        return f"masked count feature {feature} (e.g. addresses linked to the card)"
    if re.fullmatch(r"D\d+", feature):
        return f"masked time-gap feature {feature} (days, e.g. since a previous event)"
    if re.fullmatch(r"M\d", feature):
        return f"masked match flag {feature} (e.g. name on card matches address)"
    if re.fullmatch(r"V\d+", feature):
        return f"Vesta-engineered feature {feature} (meaning not published)"
    if re.fullmatch(r"id_\d+", feature):
        return f"device/network identity feature {feature} (meaning masked)"
    return feature
