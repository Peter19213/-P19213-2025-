from dataclasses import dataclass
from typing import List, Dict, Optional
from pathlib import Path

from .llm import OpenRouterLLM
from .rag import search_docs

@dataclass
class Plan:
    needs_retrieval: bool
    short_steps: List[str]

class PlannerAgent:
    def __init__(self, llm: OpenRouterLLM):
        self.llm = llm

    def plan(self, question: str) -> Plan:
        prompt = (
            "Δώσε ένα πολύ σύντομο πλάνο 2-4 βημάτων για να απαντήσεις. "
            "Απάντησε σε JSON με πεδία: needs_retrieval (true/false), steps (λίστα). "
            "needs_retrieval=true αν η απάντηση θα ωφεληθεί από τοπικές σημειώσεις/έγγραφα."
        )
        raw = self.llm.chat([
            {"role":"system","content":"Είσαι planner για agentic workflow."},
            {"role":"user","content":prompt + "\n\nΕρώτηση: " + question}
        ])

        import json, re
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if not m:
            return Plan(needs_retrieval=False, short_steps=["Κατανόηση ερώτησης", "Απάντηση"])
        try:
            data = json.loads(m.group(0))
            steps = [str(s) for s in data.get("steps", [])][:5]
            return Plan(needs_retrieval=bool(data.get("needs_retrieval", False)), short_steps=steps or ["Απάντηση"])
        except Exception:
            return Plan(needs_retrieval=False, short_steps=["Κατανόηση ερώτησης", "Απάντηση"])

class RetrieverAgent:
    def __init__(self, docs_folder: Path):
        self.docs_folder = docs_folder

    def retrieve(self, question: str) -> List[Dict[str,str]]:
        hits = search_docs(self.docs_folder, question, top_k=3)
        out = []
        for fname, snippet, score in hits:
            if score <= 0:
                continue
            out.append({"source": fname, "text": snippet, "score": f"{score:.3f}"})
        return out

class WriterAgent:
    def __init__(self, llm: OpenRouterLLM):
        self.llm = llm

    def write(self, question: str, plan: Plan, context_chunks: Optional[List[Dict[str,str]]] = None) -> str:
        ctx = ""
        if context_chunks:
            lines = []
            for c in context_chunks:
                lines.append(f"[{c['source']} | score {c['score']}] {c['text']}")
            ctx = "\n\n".join(lines)

        msg = (
            "Απάντησε στα Ελληνικά, σε φοιτητικό/απλό ύφος. "
            "Αν δεν είσαι σίγουρος, πες το. "
            "Αν δόθηκε context, χρησιμοποίησέ το και βάλε στο τέλος μικρή ενότητα 'Πηγές (τοπικά αρχεία)'."
            f"\n\nΠλάνο: {plan.short_steps}"
            f"\n\nContext:\n{ctx if ctx else '(κανένα)'}"
            f"\n\nΕρώτηση: {question}"
        )
        return self.llm.chat([
            {"role":"system","content":"Είσαι βοηθός φοιτητή."},
            {"role":"user","content":msg}
        ])

class CriticAgent:
    def __init__(self, llm: OpenRouterLLM):
        self.llm = llm

    def review(self, question: str, draft: str) -> str:
        msg = (
            "Έλεγξε την απάντηση για: (α) αν είναι πολύ γενική, (β) αν λέει πράγματα χωρίς βάση, "
            "(γ) αν χρειάζεται διευκρίνιση. "
            "Δώσε τελική βελτιωμένη απάντηση. "
            "Μην γράφεις πολλά meta σχόλια, απλά διόρθωσε."
            f"\n\nΕρώτηση: {question}\n\nΑπάντηση: {draft}"
        )
        return self.llm.chat([
            {"role":"system","content":"Είσαι reviewer/critic."},
            {"role":"user","content":msg}
        ])
