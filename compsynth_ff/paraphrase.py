"""Hook paraphrase câu template bằng LLM (OpenAI-compatible, ví dụ vLLM trong WSL2) + verifier parse ngược.

Trạng thái: chưa chạy thử. Không bắt buộc; câu không qua verifier thì giữ nguyên template.
LLM chỉ đổi cách diễn đạt; nội dung (vùng, cơ chế) phải giữ nguyên.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pandas as pd

from .io_utils import write_parquet_atomic

REGION_WORD = {"eyes": "eye", "nose": "nose", "mouth": "mouth", "skin": "skin", "boundary": "boundary"}
MECH_WORDS = {"swap": ("identity",), "reenact": ("re-enact", "reenact")}
PROMPT = ("Rewrite the following sentence about a face image in different words. Keep exactly the same facial "
          "region and the same kind of manipulation. Output only the sentence.\n\nSentence: {s}")


def verify_paraphrase(sentence: str, region: str, mechanism: str) -> bool:
    s = sentence.lower()
    if REGION_WORD[region] not in s:
        return False
    others = [w for r, w in REGION_WORD.items() if r != region]
    if any(w in s for w in others):
        return False
    return any(k in s for k in MECH_WORDS[mechanism])


def _ask(endpoint: str, model: str, sentence: str, timeout: float = 60.0) -> str:
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": PROMPT.format(s=sentence)}],
                       "temperature": 0.7, "max_tokens": 60}).encode("utf-8")
    req = urllib.request.Request(endpoint.rstrip("/") + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"].strip()


def paraphrase_manifest(manifest_path: Path, endpoint: str, model: str) -> Path:
    man = pd.read_parquet(manifest_path)
    texts, oks = [], []
    for rec in man.to_dict("records"):
        t = json.loads(rec["text"])
        ok = False
        if rec["kind"] == "fake" and t.get("mechanism"):
            try:
                cand = _ask(endpoint, model, t["sentence"])
                ok = verify_paraphrase(cand, rec["region"], t["mechanism"])
                if ok:
                    t["paraphrase"] = cand
            except Exception as e:  # LLM lỗi → giữ template
                t["paraphrase_error"] = str(e)[:200]
        texts.append(json.dumps(t))
        oks.append(ok)
    man["text"], man["paraphrase_ok"] = texts, oks
    out = Path(manifest_path).with_name("manifest_paraphrased.parquet")
    write_parquet_atomic(man, out)
    return out
