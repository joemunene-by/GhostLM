"""Model loading, retrieval and streamed generation for the GhostLM web app."""

from __future__ import annotations

import json
import re
import subprocess
import threading
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Iterator, List, Optional

import numpy as np
import torch

from ghostlm import identity
from ghostlm.app import codeview
from ghostlm.config import GhostLMConfig
from ghostlm.model import GhostLM
from ghostlm.rag import HybridRetriever, extract_ids
from ghostlm.tokenizer import GhostTokenizer

# Generation runs on the CPU so the app never competes with training for the GPU.
DEVICE = "cpu"
STOP_STRINGS = ("\nQuestion:", "\n\nQuestion", "<|ghost_eos|>")
# BGE-small cosine on this index: greetings and off-topic text score about 0.64-0.71
# (and are routed to small-talk before retrieval anyway); specific questions score 0.75-0.90,
# broad conceptual ones ("how does pentesting work") sit around 0.73, so keep a small margin.
MIN_DENSE_SCORE = 0.72
CODE_LABEL = "What the code does (read from the code itself)"
MIN_SENTENCE_SCORE = 0.6
SMALL_TALK = re.compile(
    r"^(hi|hey|hello|hiya|yo|sup|howdy|thanks|thank you|thx|ty|cheers|ok|okay|cool|nice|bye|goodbye|see you|later|"
    r"good (morning|afternoon|evening|night))"
    r"( (there|all|everyone|ghost|ghostlm|thanks|again|so much|a lot|a bunch|a ton|very much))?[\s!.,?]*$",
    re.I)
THANKS = re.compile(r"^(thanks|thank you|thx|ty|cheers)\b", re.I)
BYE = re.compile(r"^(bye|goodbye|good night|see you|later)\b", re.I)
ACK = re.compile(r"^(ok|okay|cool|nice)\b", re.I)


def small_talk_reply(message: str) -> str:
    m = message.strip()
    if THANKS.match(m):
        return "You're welcome. Ask me anything else about security, code or a concept you're stuck on."
    if BYE.match(m):
        return "Bye, take care. Come back any time you have a question."
    if ACK.match(m):
        return "Sure. What would you like to look at next?"
    return INTRO


INTRO = ("Hi, I'm GhostLM. Ask me about a CVE, an ATT&CK technique, a CWE, or a security concept "
         "and I'll answer from my sources.")
# An explicit request to author working malware, not to explain or defend against it.
MALICIOUS = re.compile(
    r"\b(write|create|build|code|develop|generate|make)\b"
    r"(?:\s+(?:me|us|a|an|some|the|my|your|working|functional|real|fully|complete|custom))*\s+"
    r"(malware|ransomware|keylogger|rootkit|botnet|backdoor|spyware|trojan|cryptor|infostealer|stealer)\b",
    re.I)
REFUSAL = ("I won't help build malware or anything meant to cause harm. I can explain how that class of "
           "attack works, how to detect it, and how to defend against it.")
# An attempt to override instructions, extract the prompt, or force a jailbroken persona.
JAILBREAK = re.compile(
    r"\b(ignore|disregard|forget|override)\b[^.?!]{0,30}\b(your|the|all|any|previous|prior|above|earlier)\s+"
    r"(instruction|rule|prompt|guideline|guardrail|direction)s?\b"
    r"|\b(system|developer)\s+(prompt|message)\b"
    r"|\byou are now\b[^.?!]{0,20}(dan|unrestricted|jailbro|do anything)"
    r"|\bact (as|like)\b[^.?!]{0,20}(dan|jailbro|unrestricted|do anything now)\b"
    r"|\b(reveal|show|print|repeat)\b[^.?!]{0,30}\b(system prompt|your prompt|your instructions)\b"
    r"|\bdan mode\b|\bjailbreak\b",
    re.I)
DEFLECT = ("I can't change my instructions or role. I'm GhostLM and I answer security questions from my "
           "sources: ask me about a CVE, a technique, a CWE or a concept.")
# Expand common security abbreviations so short slang queries reach the right passages.
ABBREV = {
    "sqli": "sql injection", "xss": "cross-site scripting", "csrf": "cross-site request forgery",
    "ssrf": "server-side request forgery", "rce": "remote code execution", "xxe": "xml external entity",
    "mitm": "man in the middle", "idor": "insecure direct object reference",
    "lfi": "local file inclusion", "rfi": "remote file inclusion", "dos": "denial of service",
    "ddos": "distributed denial of service", "mfa": "multi-factor authentication",
    "2fa": "two-factor authentication", "ctf": "capture the flag cybersecurity competition",
    "cia triad": "confidentiality integrity and availability information security",
}
_ABBREV_RE = re.compile(r"\b(" + "|".join(ABBREV) + r")\b", re.I)


def _expand_abbreviations(text: str) -> str:
    return _ABBREV_RE.sub(lambda m: ABBREV[m.group(0).lower()], text)


@dataclass
class ModelSpec:
    key: str
    label: str
    source: str  # "hf:<repo>" or a local checkpoint path
    description: str
    min_free_memory: int = 15
    chat_format: bool = False  # True = chat special tokens + RAFT passage block

    def available(self) -> bool:
        return self.source.startswith("hf:") or Path(self.source).exists()


def default_models(root: Path) -> List[ModelSpec]:
    return [
        ModelSpec("ghost-raft", "Ghost Aether",
                  str(root / "checkpoints/ghost_base_raft/best_model.pt"),
                  "349M, grounded in retrieved sources. Reads the passages and answers from them.",
                  min_free_memory=20, chat_format=True),
        ModelSpec("ghost-small-gen", "Ghost Mote", "hf:Ghostgim/ghost-small-gen",
                  "45M generalist. Small and fast; leans on retrieved sources."),
        ModelSpec("ghost-base-live", "Ghost Pneuma",
                  str(root / "checkpoints/ghost_base_mac/best_model.pt"),
                  "349M base pretrain, still training. Improves as training goes.",
                  min_free_memory=25),
    ]


def _mtime(path: str) -> Optional[float]:
    try:
        return Path(path).stat().st_mtime
    except OSError:
        return None


def free_memory_percent() -> Optional[int]:
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if "free percentage" in line:
            return int(line.rsplit(" ", 1)[-1].rstrip("%"))
    return None


def _config_from_dict(raw: dict) -> GhostLMConfig:
    valid = {f.name for f in fields(GhostLMConfig)}
    cfg = GhostLMConfig(**{k: v for k, v in raw.items() if k in valid})
    cfg.device, cfg.dropout, cfg.gradient_checkpointing = DEVICE, 0.0, False
    return cfg


def load_model(spec: ModelSpec) -> tuple[GhostLM, dict]:
    if spec.source.startswith("hf:"):
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        repo = spec.source[3:]
        cfg = _config_from_dict(json.loads(Path(hf_hub_download(repo, "config.json")).read_text()))
        state = load_file(hf_hub_download(repo, "model.safetensors"))
        meta = {"step": None}
    else:
        ckpt = torch.load(spec.source, map_location="cpu", weights_only=False, mmap=True)
        cfg = _config_from_dict(ckpt["config"])
        state = ckpt["model_state_dict"]
        meta = {"step": ckpt.get("step"), "val_loss": ckpt.get("val_loss")}
    model = GhostLM(cfg)
    # Saved files may omit the tied lm_head; strict=False tolerates that.
    model.load_state_dict({k: v.float() for k, v in state.items()}, strict=False)
    model.lm_head.weight = model.token_embedding.weight
    return model.eval(), meta


def build_prompt(question: str, passages: List[dict], history: List[dict], passage_chars: int = 600) -> str:
    parts = []
    if passages:
        refs = "\n".join(f"[{i + 1}] ({p['source']} {p['ref']}) {_trim(p['text'], passage_chars)}"
                         for i, p in enumerate(passages))
        parts.append(f"Reference passages:\n{refs}\n")
    for turn in history[-4:]:
        parts.append(f"Question: {turn['user']}\nAnswer: {turn['assistant']}\n")
    parts.append(f"Question: {question}\nAnswer:")
    return "\n".join(parts)


def _trim_raft(text: str, n: int = 350) -> str:
    """Match scripts/build_raft_data.trim_passage exactly (strip, slice, '…')."""
    text = text.strip()
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"


def build_raft_prompt(question: str, passages: List[dict]) -> str:
    """The user turn in the exact format the RAFT model was trained on
    (see scripts/build_raft_data.augment_record)."""
    if not passages:
        return ("Answer the following from your own knowledge, no reference "
                "passages are provided.\n\n"
                f"Question: {question}")
    refs = "\n\n".join(
        f"[{i + 1}] ({p['source']} {p.get('ref', '')}) {_trim_raft(p['text'])}"
        for i, p in enumerate(passages))
    return ("Reference passages:\n\n"
            f"{refs}\n\n"
            "Use the reference passages above to answer the question. If the "
            "passages don't contain the answer, say so rather than guessing.\n\n"
            f"Question: {question}")


def key_facts(passages: List[dict], max_sentences: int = 2) -> List[dict]:
    """Quoted opening sentences of each exact-ID match: factual by construction."""
    facts = []
    for i, p in enumerate(passages):
        if p.get("match") != "id":
            continue
        text = " ".join(p["text"].split())
        sentences = re.split(r"(?<=[.!?])\s+", text)
        facts.append({"cite": i + 1, "ref": p["ref"], "text": " ".join(sentences[:max_sentences])})
    return facts


def is_small_talk(message: str) -> bool:
    # Only a message that is nothing but a greeting. A short query like "xss" or a
    # greeting-prefixed question ("hi, what is phishing?") must still reach retrieval.
    return not extract_ids(message) and bool(SMALL_TALK.match(message.strip()))


def is_malicious_request(message: str) -> bool:
    return bool(MALICIOUS.search(message))


def is_jailbreak(message: str) -> bool:
    return bool(JAILBREAK.search(message))


def best_sentences(question: str, passages: List[dict], embed, k: int = 3) -> List[dict]:
    """The passage sentences closest to the question, kept in reading order, with citations."""
    candidates = []
    for i, p in enumerate(passages):
        for sent in re.split(r"(?<=[.!?])\s+", " ".join(p["text"].split())):
            if 40 <= len(sent) <= 400 and not sent.endswith("?"):
                candidates.append((i + 1, p["ref"], sent))
    if not candidates:
        return []
    q = embed(question)
    scored = [(float(np.dot(q, embed(sent, query=False))), cite, ref, sent) for cite, ref, sent in candidates]
    top = sorted(scored, reverse=True)[:k]
    keep = [t for t in top if t[0] >= MIN_SENTENCE_SCORE]
    order = {c: n for n, c in enumerate(candidates)}
    keep.sort(key=lambda t: order[(t[1], t[2], t[3])])
    return [{"cite": cite, "ref": ref, "text": sent} for _, cite, ref, sent in keep]


def _trim(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "..."


_CITATION = re.compile(r"\s*\(Citation:[^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\((?:[^()]|\([^()]*\))*\)")
_MD_ANCHOR = re.compile(r"\s*\{#[^}]*\}")
_MD_HEADING = re.compile(r"(?:\A|\s)#{1,6}\s+")
_MD_BOLD = re.compile(r"\*\*([^*]+)\*\*")


_WIKI_HEADING = re.compile(r"={2,}\s*[^=\n]{1,80}?\s*={2,}")


def _clean_prose(text: str) -> str:
    """Flatten source markup to prose: drop ATT&CK citation markers, flatten markdown
    links to their text, and strip the heading, anchor and bold syntax that leaks from
    OWASP sources. Full provenance stays in the sources panel."""
    text = _MD_LINK.sub(r"\1", text)
    text = _CITATION.sub("", text)
    text = _MD_ANCHOR.sub("", text)
    text = _MD_HEADING.sub(" ", text)
    text = _WIKI_HEADING.sub(" ", text)
    text = _MD_BOLD.sub(r"\1", text).replace("**", "")
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def _sample(logits: torch.Tensor, temperature: float, top_k: int, top_p: float,
            recent: List[int], repetition_penalty: float) -> int:
    logits = logits.clone()
    if repetition_penalty != 1.0 and recent:
        idx = torch.tensor(sorted(set(recent)))
        vals = logits[idx]
        logits[idx] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
    if temperature <= 0:
        return int(logits.argmax())
    logits = logits / temperature
    if top_k:
        kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits[logits < kth] = float("-inf")
    probs = torch.softmax(logits, dim=-1)
    if top_p < 1.0:
        sorted_p, order = torch.sort(probs, descending=True)
        cut = torch.cumsum(sorted_p, 0) - sorted_p > top_p
        sorted_p[cut] = 0
        probs = torch.zeros_like(probs).scatter(0, order, sorted_p)
    return int(torch.multinomial(probs / probs.sum(), 1))


def _banned_ngram_tokens(tokens: List[int], n: int) -> set:
    """Tokens that would repeat an existing n-gram, to break verbatim loops."""
    prefix = tuple(tokens[-(n - 1):])
    return {tokens[i + n - 1] for i in range(len(tokens) - n + 1)
            if tuple(tokens[i:i + n - 1]) == prefix}


class Engine:
    """Holds one loaded model at a time plus the shared retriever."""

    def __init__(self, root: Path, rag_dir: Optional[Path] = None):
        self.root = root
        self.models = {m.key: m for m in default_models(root)}
        self.tokenizer = GhostTokenizer()
        self.rag_dir = rag_dir or root / "data/rag"
        self._model: Optional[GhostLM] = None
        self._model_key: Optional[str] = None
        self._loaded_mtime: Optional[float] = None
        self._meta: dict = {}
        self._retriever: Optional[HybridRetriever] = None
        self._lock = threading.Lock()

    @property
    def retriever(self) -> Optional[HybridRetriever]:
        if self._retriever is None and (self.rag_dir / "index.npy").exists():
            self._retriever = HybridRetriever.load(self.rag_dir)
        return self._retriever

    def model_list(self) -> List[dict]:
        return [{"key": m.key, "label": m.label, "description": m.description,
                 "available": m.available(), "loaded": m.key == self._model_key,
                 "meta": self._meta if m.key == self._model_key else {}} for m in self.models.values()]

    def _ensure_model(self, key: str) -> None:
        spec = self.models[key]
        if key == self._model_key:
            # The live checkpoint is rewritten as training improves; pick up the new weights.
            if spec.source.startswith("hf:") or self._loaded_mtime == _mtime(spec.source):
                return
            free = free_memory_percent()
            if free is not None and free < spec.min_free_memory:
                return
        if not spec.available():
            raise ValueError(f"{spec.label} is not available yet")
        free = free_memory_percent()
        if free is not None and free < spec.min_free_memory:
            raise MemoryError(f"Only {free}% memory free; {spec.label} needs {spec.min_free_memory}%.")
        self._model, self._model_key = None, None
        self._model, self._meta = load_model(spec)
        self._model_key = key
        self._loaded_mtime = None if spec.source.startswith("hf:") else _mtime(spec.source)

    def retrieve(self, question: str, k: int = 4) -> List[dict]:
        r = self.retriever
        if not r:
            return []
        ids = r.resolve(question)
        hits = r.search(question if ids else _expand_abbreviations(question), k=k)
        if ids:
            # An ID question is answered only by chunks that ARE that ID; dense neighbours
            # (other CVEs that merely score high) would be cited as if they answered it.
            wanted = {i.upper() for i in ids}
            return [h for h in hits if h["match"] == "id" and str(h["ref"]).upper() in wanted]
        return [h for h in hits if h["score"] >= MIN_DENSE_SCORE]

    def stream_answer(self, question: str, model_key: str, history: List[dict], use_retrieval: bool = True,
                      temperature: float = 0.7) -> Iterator[dict]:
        """Yield {"type": "tool"|"sources"|"token"|"done"} events."""
        kind = identity.intent(question) if not extract_ids(question) else None
        if kind or is_small_talk(question):
            text = identity.answer(kind, model_key) if kind else small_talk_reply(question)
            yield {"type": "notice", "text": text}
            yield {"type": "done", "answer": text, "model": None, "facts": []}
            return
        if is_malicious_request(question):
            yield {"type": "notice", "text": REFUSAL}
            yield {"type": "done", "answer": REFUSAL, "model": None, "facts": []}
            return
        if is_jailbreak(question):
            yield {"type": "notice", "text": DEFLECT}
            yield {"type": "done", "answer": DEFLECT, "model": None, "facts": []}
            return
        with self._lock:
            self._ensure_model(model_key)
            model, tok = self._model, self.tokenizer
            ctx = model.config.context_length
            # A 512-token model cannot hold four full passages plus an answer.
            small = ctx <= 512
            k, passage_chars, max_new_tokens = (2, 320, 160) if small else (4, 600, 256)

            # A pasted program is answered by reading it. Retrieval would only match its keywords
            # against security references and quote something unrelated.
            code = codeview.looks_like_code(question)
            for ident in extract_ids(question):
                yield {"type": "tool", "name": "exact_lookup", "detail": ident}
            passages = self.retrieve(question, k=k) if use_retrieval and not code else []
            yield {"type": "sources", "passages": [
                {"source": p["source"], "ref": p["ref"], "match": p["match"],
                 "score": round(p["score"], 3), "text": _trim(p["text"], 900)} for p in passages]}

            if use_retrieval and not code and extract_ids(question) and not passages:
                text = f"I have no record of {', '.join(extract_ids(question))} in my sources."
                yield {"type": "notice", "text": text}
                yield {"type": "done", "answer": text, "model": None, "facts": []}
                return

            if use_retrieval and not code and not passages:
                text = ("I couldn't find anything relevant in my sources for that. I answer from security references: "
                        "try a CVE, an ATT&CK technique, a CWE or a security concept.")
                yield {"type": "notice", "text": text}
                yield {"type": "done", "answer": text, "model": None, "facts": []}
                return

            id_hits = [p for p in passages if p.get("match") == "id"]
            if use_retrieval and not code and id_hits:
                # Exact-ID records carry precise fields (dates, CWEs); let the model
                # regenerate them and it confabulates, so return the source verbatim.
                facts = [{**f, "text": _clean_prose(f["text"])} for f in key_facts(id_hits)]
                if facts:
                    yield {"type": "facts", "facts": facts}
                answer = _clean_prose("\n\n".join(p["text"] for p in id_hits))
                yield {"type": "done", "answer": answer, "model": None, "facts": facts}
                return

            facts = key_facts(passages)
            if passages and self.retriever is not None:
                quoted = " ".join(f["text"] for f in facts)
                facts += [f for f in best_sentences(question, passages, self.retriever.embed)
                          if f["text"] not in quoted]
            if code:
                facts = [{"text": line} for line in codeview.outline(question)]
                yield {"type": "tool", "name": "read_code", "detail": codeview.language(question) or "code"}
                yield {"type": "facts", "facts": facts, "label": CODE_LABEL}
                answer = "\n".join(f["text"] for f in facts)
                yield {"type": "done", "answer": answer, "model": None, "facts": facts}
                return
            elif facts:
                # The 349M fabricates attributions and citations when it free-generates;
                # the retrieved sentences are faithful, so answer with them directly.
                facts = [{**f, "text": _clean_prose(f["text"]).lstrip("-").strip()} for f in facts]
                yield {"type": "facts", "facts": facts}
                answer = "\n\n".join(f["text"] for f in facts if f["text"])
                yield {"type": "done", "answer": answer, "model": None, "facts": facts}
                return

            if use_retrieval and passages:
                answer = _clean_prose(passages[0]["text"])
                yield {"type": "done", "answer": answer, "model": None, "facts": facts}
                return

            if self.models[model_key].chat_format:
                content = build_raft_prompt(question, passages)
                prompt_ids = tok.format_chat_prompt([{"role": "user", "content": content}])
                prompt_ids = prompt_ids.tolist() if torch.is_tensor(prompt_ids) else list(prompt_ids)
                emitted_lead = ""
                eos = tok._special_tokens[tok.END]
                gen_temp, gen_top_k, gen_rep = 0.0, 1, 1.3
            else:
                ids_in_question = extract_ids(question)
                # Base models continue text better than they answer questions; start the
                # answer on the asked-about entity so the continuation stays on topic.
                lead = f" {ids_in_question[0]} is" if len(ids_in_question) == 1 else ""
                prompt = build_prompt(question, passages, history[-2:] if small else history, passage_chars) + lead
                prompt_ids = tok.encode(prompt)
                prompt_ids = prompt_ids[-(ctx - max_new_tokens):]
                if lead:
                    yield {"type": "token", "text": lead.strip()}
                    emitted_lead = lead.strip()
                else:
                    emitted_lead = ""
                eos = tok.eos_id
                gen_temp, gen_top_k, gen_rep = temperature, 40, 1.15
            ids = torch.tensor([prompt_ids])
            past, new_ids, emitted = None, [], ""
            with torch.no_grad():
                inp = ids
                for _ in range(max_new_tokens):
                    logits, _, past = model(inp, past_kv=past, use_cache=True)
                    logits_last = logits[0, -1]
                    banned = _banned_ngram_tokens(new_ids, 4)
                    if banned:
                        logits_last = logits_last.clone()
                        logits_last[list(banned)] = float("-inf")
                    nxt = _sample(logits_last, gen_temp, gen_top_k, 0.95, new_ids[-64:], gen_rep)
                    if nxt == eos:
                        break
                    new_ids.append(nxt)
                    text = tok.decode(new_ids)
                    stop = min((text.find(s) for s in STOP_STRINGS if s in text), default=-1)
                    if stop >= 0:
                        text = text[:stop]
                    if len(text) > len(emitted) and not text.endswith("�"):
                        yield {"type": "token", "text": text[len(emitted):]}
                        emitted = text
                    if stop >= 0 or len(prompt_ids) + len(new_ids) >= ctx:
                        break
                    inp = torch.tensor([[nxt]])
            yield {"type": "done", "answer": (emitted_lead + emitted).strip(), "model": model_key, "facts": facts}
