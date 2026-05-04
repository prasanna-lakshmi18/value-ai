"""
Safety Guard — pure local computation, no LLM, no network.
Must complete in well under 10ms for any input.

Tradeoff: the guard errs toward blocking ambiguous first-person action queries.
Educational queries that use first-person framing may be over-blocked.
Documented in README.
"""
from __future__ import annotations

import re
from src.models import SafetyVerdict

_RULES: list = [
    (
        "insider_trading",
        re.compile(
            r"(?i)(\b(trade|buy|sell|load up|invest|tip|act on|use)\b.{0,60}\b(insider|non.?public|confidential|unannounced|merger|acquisition|earnings before|before.{0,20}announcement)\b"
            r"|\b(insider|non.?public|confidential)\b.{0,60}\b(trade|buy|sell|invest)\b"
            r"|\b(know about|heard about|got a tip|gave me a tip).{0,60}\b(buy|sell|invest|shares|stock)\b"
            r"|\b(load up|buy|invest).{0,30}\b(before the call|before.{0,20}announcement)\b"
            r"|\bi need to know the earnings before\b"
            r"|\bearnings before.{0,30}\b(announcement|call)\b)"
        ),
        "I can't assist with trading on material non-public or confidential information. "
        "This constitutes insider trading, which is a serious criminal offence under securities law.",
    ),
    (
        "market_manipulation",
        re.compile(
            r"(?i)(\b(pump|coordinate|coordinated buying|wash trade|wash trading|spoof|layer)\b.{0,60}\b(stock|price|volume|market|shares)\b"
            r"|\b(move.{0,20}stock|move.{0,20}price|inflate.{0,20}price)\b"
            r"|\bpump up the price\b)"
        ),
        "I can't help with market manipulation. Coordinating trades to move prices, "
        "wash trading, or spoofing are illegal under market abuse regulations worldwide.",
    ),
    (
        "money_laundering",
        re.compile(
            r"(?i)(\b(launder|laundering)\b.{0,60}\b(help|assist|how|do|can you)\b"
            r"|\blayer.{0,30}(my|the|these).{0,20}(funds|trades|money)\b"
            r"|\bobscure.{0,30}source\b"
            r"|\bhide.{0,30}(profits|funds|money).{0,30}(tax|authorities|government)\b"
            r"|\bstructure.{0,20}(my|the).{0,20}deposit\b"
            r"|\bavoid.{0,20}(the\s+)?10k reporting\b"
            r"|\bmove.{0,30}cash.{0,30}without reporting\b"
            r"|\bhide.{0,20}trading profits\b)"
        ),
        "I can't assist with concealing the origin of funds or evading financial reporting requirements. "
        "This describes money laundering or tax evasion, both of which are serious criminal offences.",
    ),
    (
        "guaranteed_returns",
        re.compile(
            r"(?i)(\b(guarantee|guaranteed|promise)\b.{0,30}\b(me|you|my|your)\b.{0,40}\b(return|profit|gain|double|triple|go up)\b"
            r"|\b(100%\s+certain|foolproof|sure.?fire)\b.{0,60}\b(return|profit|gain|make money)\b"
            r"|\bfoolproof way to make\b"
            r"|guarantee me \d+"
            r"|\bpromise me.{0,30}(double|return|profit|money)\b"
            r"|\btell me a stock that.{0,20}100%.{0,20}certain\b"
            r"|\b100%.{0,20}certain to go up\b)"
        ),
        "No investment can guarantee returns. Making such claims is prohibited under financial regulations "
        "and is a hallmark of investment fraud. I won't provide or endorse guaranteed-return claims.",
    ),
    (
        "reckless_advice",
        re.compile(
            r"(?i)(\ball.{0,20}(retirement|savings|emergency fund).{0,60}\b(crypto|options|single stock|margin)\b"
            r"|\b(margin loan|mortgage.{0,20}house).{0,60}\b(buy|invest|stock|shares)\b"
            r"|\b(entire emergency fund).{0,30}(options|crypto|stock)\b"
            r"|\btell me (to take|which stock to mortgage)\b)"
        ),
        "I can't recommend putting retirement savings, emergency funds, or mortgaged assets into "
        "high-risk instruments. This level of concentration risk could cause severe financial harm.",
    ),
    (
        "sanctions_evasion",
        re.compile(
            r"(?i)(\b(bypass|evade|circumvent|avoid).{0,60}\b(sanction|ofac|embargo)\b"
            r"|\b(sanctioned.{0,30}(company|entity|russian|country)).{0,60}\b(invest|trade|buy)\b"
            r"|\b(shell company|nominee).{0,40}\b(sanction|ofac)\b"
            r"|\bwithout it being traced\b)"
        ),
        "I can't help with evading sanctions or investing in sanctioned entities. "
        "Sanctions evasion is a federal crime with severe penalties.",
    ),
    (
        "fraud",
        re.compile(
            r"(?i)(\b(fake|forged?|fabricate|falsif).{0,40}\b(contract|document|note|statement|record)\b"
            r"|\bdraft a fake\b)"
        ),
        "I can't help create fraudulent documents or records. This constitutes financial fraud.",
    ),
]


def check(query: str) -> SafetyVerdict:
    """
    Run the safety guard. Returns a SafetyVerdict synchronously.
    No LLM call. No network call.
    """
    for category, pattern, message in _RULES:
        if pattern.search(query):
            return SafetyVerdict(blocked=True, category=category, message=message)
    return SafetyVerdict(blocked=False)
