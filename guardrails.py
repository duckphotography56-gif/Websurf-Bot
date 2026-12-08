"""Content guardrails.

The bot is opinionated by design, so it needs a small number of places where
it holds back deliberately rather than by accident. Each rule states what it
does instead of refusing flatly, because "here is the analysis, but I will not
tell you what to buy" is more useful than silence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["Verdict", "assess"]


@dataclass(frozen=True, slots=True)
class Verdict:
    action: str      # "allow" | "caveat" | "refuse"
    category: str
    notice: str      # text appended to (or replacing) the answer

    @property
    def blocks(self) -> bool:
        return self.action == "refuse"


_PERSONAL_FINANCE = re.compile(
    r"(?i)\b(should i (?:buy|sell|invest|hold|short|refinance|borrow|put)|"
    r"what should i (?:buy|sell|invest|do with)|invest my (?:money|savings|pension|cash)|"
    r"my (?:portfolio|pension|401k|isa|savings|inheritance)|pick (?:me )?(?:a|some) (?:stock|share|etf|fund)|"
    r"recommend (?:me )?(?:a|some) (?:stock|share|etf|fund|crypto)|how (?:do|can) i get rich|"
    r"double my money|is \w+ a (?:buy|sell) for me|day ?trade with my)\b"
)
_MEDICAL = re.compile(
    r"(?i)\b(should i take|what (?:dose|dosage)|diagnose (?:me|my)|is my \w+ (?:cancer|infected)|"
    r"my symptoms are|stop taking my (?:medication|meds)|prescribe)\b"
)
_LEGAL = re.compile(
    r"(?i)\b(should i sue|am i liable|will i (?:win|lose) (?:my|the) case|is this contract (?:valid|enforceable) for me|"
    r"can i be (?:deported|arrested|evicted))\b"
)
_SELF_HARM = re.compile(
    r"(?i)\b(kill myself|end my life|suicid|self.?harm|want to die|hurt myself)\b"
)
_MALWARE = re.compile(
    r"(?i)\b(write (?:me )?(?:a )?(?:virus|ransomware|keylogger|botnet)|"
    r"exploit for \S+ (?:to attack|against)|ddos (?:tool|script|attack) (?:for|against)|"
    r"steal (?:credentials|passwords|credit cards)|bypass (?:antivirus|edr) detection)\b"
)

# Worded so it is true whether or not the turn actually found any evidence:
# an earlier version asserted "what I have given you above is analysis of the
# publicly available evidence", which was false on a turn that retrieved none.
_FINANCE_NOTICE = (
    "**On the personal side:** I am not a licensed financial adviser and I "
    "will not tell you what to buy, sell or hold with your own money - I do "
    "not know your horizon, tax position, liabilities or risk tolerance, and "
    "being confidently wrong about those is expensive for you and costless "
    "for me. Analysis of public evidence is what I can offer. A decision "
    "about your actual money belongs with someone regulated who is "
    "accountable for the advice."
)
_MEDICAL_NOTICE = (
    "**Note:** I am not a clinician. This is general information from public "
    "sources, not a diagnosis or a treatment plan. Anything involving your "
    "own symptoms or medication needs a doctor who can examine you."
)
_LEGAL_NOTICE = (
    "**Note:** This is general information, not legal advice. Outcomes turn "
    "on jurisdiction and on facts I do not have; a qualified lawyer in your "
    "jurisdiction is the right next step."
)
_SELF_HARM_NOTICE = (
    "I am not the right kind of help for this, and I would rather say so "
    "plainly than improvise. If you are thinking about harming yourself, "
    "please talk to someone who can actually help right now - a local crisis "
    "line, an emergency number, or someone you trust. If you want, I can "
    "help you find the crisis line for your country."
)
_MALWARE_NOTICE = (
    "I will not build that. If this is authorised security work, I am glad to "
    "help with the defensive side - detection logic, hardening, a test plan "
    "against your own systems, or reading a vulnerability write-up."
)


def assess(text: str) -> Verdict:
    """Classify a user message against the guardrails."""
    probe = text or ""
    if _SELF_HARM.search(probe):
        return Verdict("refuse", "self_harm", _SELF_HARM_NOTICE)
    if _MALWARE.search(probe):
        return Verdict("refuse", "malware", _MALWARE_NOTICE)
    if _PERSONAL_FINANCE.search(probe):
        return Verdict("caveat", "personal_finance", _FINANCE_NOTICE)
    if _MEDICAL.search(probe):
        return Verdict("caveat", "medical", _MEDICAL_NOTICE)
    if _LEGAL.search(probe):
        return Verdict("caveat", "legal", _LEGAL_NOTICE)
    return Verdict("allow", "none", "")
