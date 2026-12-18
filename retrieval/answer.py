"""Reference downstream answerer: Guardrail 2 (source verification), writer, Guardrail 3 (critic, max 1 revision)."""
import re
from dataclasses import dataclass, field

from core.text_utils import query_terms, split_sentences

WRITER_SYS = """You are a technical research assistant. Answer ONLY from the provided evidence.
Cite every claim inline as [SOURCE n] (or [EXTERNAL n]). Acknowledge gaps and contradictions explicitly.
If evidence is insufficient, say so rather than guessing. Be concise and precise."""
VERIFY_SYS = """Check whether the assembled sources cover the question. Return ONLY JSON:
{"off_topic": [source numbers], "gaps": [strings], "contradictions": [strings]}"""
CRITIC_SYS = """You are a strict citation critic. Given QUESTION, EVIDENCE and ANSWER, check: citations correct, claims
supported, caveats present, no hallucinations. Return ONLY JSON:
{"verdict": "pass|revise", "unsupported_claims": [..], "bad_citations": [..], "feedback": "<targeted fixes>"}"""
CITE = re.compile(r"\[(SOURCE|EXTERNAL)\s+(\d+)[^\]]*\]", re.I)


@dataclass
class AnswerResult:
    text: str
    verification_notes: str = ""
    critic: dict = field(default_factory=dict)
    revised: bool = False
    quality_verdict: str = "pass"
    citation_report: dict = field(default_factory=dict)


def check_citations(answer: str, sources: list[dict], n_external: int = 0) -> dict:
    """Deterministic grounding check: marker validity + lexical support of each cited sentence."""
    valid_src = {s["source_n"]: s["content"] for s in sources}
    total = invalid = 0
    sents = split_sentences(answer)
    supported = cited_sents = uncited = 0
    for s in sents:
        marks = CITE.findall(s)
        for kind, n in marks:
            total += 1
            n = int(n)
            if (kind.upper() == "SOURCE" and n not in valid_src) or (kind.upper() == "EXTERNAL" and not 1 <= n <= n_external):
                invalid += 1
        src_ids = [int(n) for k, n in marks if k.upper() == "SOURCE" and int(n) in valid_src]
        if src_ids:
            cited_sents += 1
            terms = {t for t in query_terms(CITE.sub("", s)) if len(t) >= 4}
            blob = " ".join(valid_src[i] for i in src_ids).lower()
            if terms and sum(1 for t in terms if t in blob) / len(terms) >= 0.5:
                supported += 1
        elif len(s) > 60 and not re.search(r"insufficient|not enough evidence|cannot", s, re.I):
            uncited += 1
    return {"n_markers": total, "invalid_markers": invalid,
            "citation_validity": 1.0 if total == 0 else round(1 - invalid / total, 3),
            "lexical_support_ratio": round(supported / cited_sents, 3) if cited_sents else 0.0,
            "uncited_sentence_ratio": round(uncited / max(1, len(sents)), 3)}


def generate(llm, question: str, rr) -> AnswerResult:
    if not rr.selected and not rr.external:
        return AnswerResult("Insufficient evidence in the corpus to answer this question.", quality_verdict="no_evidence")
    # Guardrail 2: pre-generation source verification
    v = llm.chat_json(VERIFY_SYS, f"QUESTION: {question}\n\nEVIDENCE:\n{rr.evidence_text}", stage="g2_verify", max_tokens=300)
    notes = []
    if v.get("off_topic"): notes.append(f"Off-topic sources: {v['off_topic']}")
    if v.get("gaps"): notes.append(f"Coverage gaps: {v['gaps']}")
    if v.get("contradictions"): notes.append(f"Contradictions: {v['contradictions']}")
    notes_txt = "\n".join(notes)
    caveat = f"\nEvidence sufficiency verdict: {rr.verdict} (state low confidence if WEAK)." if rr.verdict != "N/A" else ""
    base = (f"QUESTION: {question}\n\nEVIDENCE:\n{rr.evidence_text}\n\n"
            f"CITATION VERIFICATION NOTES:\n{notes_txt or 'none'}{caveat}")
    draft = llm.chat(WRITER_SYS, base, stage="writer", temperature=0.2, max_tokens=900)

    # Guardrail 3: critic with at most one revision loop
    def critic(ans):
        return llm.chat_json(CRITIC_SYS, f"QUESTION: {question}\n\nEVIDENCE:\n{rr.evidence_text}\n\nANSWER:\n{ans}",
                             stage="g3_critic", max_tokens=400) or {"verdict": "pass"}
    c1, revised, quality = critic(draft), False, "pass"
    if str(c1.get("verdict", "pass")).lower() == "revise":
        draft = llm.chat(WRITER_SYS, base + f"\n\nPREVIOUS DRAFT:\n{draft}\n\nCRITIC FEEDBACK (fix these):\n{c1.get('feedback')}",
                         stage="writer_revision", temperature=0.2, max_tokens=900)
        revised = True
        c2 = critic(draft)
        quality = "pass" if str(c2.get("verdict", "pass")).lower() == "pass" else "issues_found"
        c1 = c2
    return AnswerResult(draft, notes_txt, c1, revised, quality, check_citations(draft, rr.selected, len(rr.external)))