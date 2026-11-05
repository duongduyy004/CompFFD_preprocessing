"""P3 — CompAnno: annotation ngôn ngữ L4 (template), L5 (LLM paraphrase + verifier), L6 (hỏi–đáp).

Nguyên tắc: NỘI DUNG lấy từ L1/L3 (log CompSynth). LLM chỉ nhận text, chỉ đổi cách diễn đạt; câu nào
verifier parse ngược không khớp hoàn toàn với L1/L3 thì bỏ.

Lệch nhỏ so với đề cương (ghi lại để đưa vào nhật ký thay đổi nếu chốt): ví dụ few-shot trong prompt
paraphrase được VIẾT DẠNG KHUYẾT ([ARTIFACT], [REGION]) thay vì "chỉ lấy từ tổ hợp seen". Lý do: pool
annotation dùng chung cho 9 split và ô nào cũng unseen ở 3 split, nên không có ví dụ lexical nào an toàn
cho mọi split; ví dụ khuyết không chứa cặp (vùng, loại) nào.
"""
from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from dataclasses import dataclass, field

import numpy as np

import config as C

# ---------------------------------------------------------------- từ điển (tiếng Anh)
REGION_SYN = {
    "eyes": ["eyes", "eye region", "eyes and eyebrows", "periocular area"],
    "nose": ["nose", "nose region", "nasal area"],
    "mouth": ["mouth", "lips", "mouth region", "lip area"],
    "skin": ["skin", "facial skin", "skin surface", "skin area"],
    "boundary": ["face boundary", "facial contour", "face outline", "face border"],
}
ARTIFACT_SYN = {
    "A0": ["seam-only trace", "self-blend seam", "bare seam"],
    "A1": ["blending boundary", "blending seam", "splicing edge", "blend line"],
    "A2": ["color mismatch", "lighting inconsistency", "color and illumination shift", "tone mismatch"],
    "A3": ["resampling artifacts", "upscaling traces", "resolution inconsistency", "interpolation artifacts"],
    "A4": ["over-smoothed texture", "texture smoothing", "smeared texture", "waxy smoothing"],
    "A5": ["geometric warping", "shape distortion", "warped geometry", "geometric distortion"],
    "A6": ["inpainting artifacts", "generative inpainting traces", "diffusion inpainting traces",
           "synthesized content"],
}
SEVERITY_SYN = {"subtle": ["subtle", "faint", "slight"], "moderate": ["moderate", "noticeable"],
                "obvious": ["obvious", "strong", "clearly visible"]}
FAKE_WORDS = ["fake", "manipulated", "forged", "altered", "tampered", "edited"]
REAL_WORDS = ["real", "genuine", "unmanipulated", "unaltered", "unedited"]
PRISTINE_WORDS = ["pristine", "natural", "untouched", "intact", "normal", "clean", "authentic", "unaffected"]
NEG_WORDS = ["no", "not", "without", "none", "free of", "never"]
OOV_REGION_WORDS = ["chin", "forehead", "cheek", "cheeks", "jaw", "jawline", "ear", "ears", "hair",
                    "hairline", "neck", "teeth", "eyelid", "eyelids", "temple", "temples", "background"]

ARTIFACT_NAME = {a: ARTIFACT_SYN[a][0] for a in ARTIFACT_SYN}    # tên chuẩn dùng trong đáp án L6
REGION_NAME = {r: REGION_SYN[r][0] for r in REGION_SYN}
_PLURAL_REGION = {"eyes", "lips", "eyes and eyebrows"}


def vocab_hash() -> str:
    blob = json.dumps([REGION_SYN, ARTIFACT_SYN, SEVERITY_SYN, FAKE_WORDS, REAL_WORDS, PRISTINE_WORDS,
                       NEG_WORDS, OOV_REGION_WORDS, TEMPLATE_VERSION], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


TEMPLATE_VERSION = "L4v1-L6v1"


# ---------------------------------------------------------------- parse (dùng chung cho verifier và quét leakage)
def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower().replace("-", " ").replace("[", "").replace("]", "")).strip()


def _alt(phrases):
    ps = sorted({_norm(p) for p in phrases}, key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(re.escape(p) for p in ps) + r")\b")


_LOOKUP = {}
for _r, _ps in REGION_SYN.items():
    for _p in _ps:
        _LOOKUP[_norm(_p)] = ("R", _r)
for _a, _ps in ARTIFACT_SYN.items():
    for _p in _ps:
        _LOOKUP[_norm(_p)] = ("A", _a)
for _s, _ps in SEVERITY_SYN.items():
    for _p in _ps:
        _LOOKUP[_norm(_p)] = ("S", _s)
_TERM_RE = _alt(_LOOKUP)
_FAKE_RE, _REAL_RE = _alt(FAKE_WORDS), _alt(REAL_WORDS)
_PRIS_RE, _NEG_RE, _OOV_RE = _alt(PRISTINE_WORDS), _alt(NEG_WORDS), _alt(OOV_REGION_WORDS)
_CLAUSE_RE = re.compile(r"[.;:!?]|\bwhile\b|\bbut\b|\bwhereas\b|\bexcept\b|\bhowever\b")


@dataclass
class Parsed:
    verdict: str | None = None                  # fake | real | None (không rõ / mâu thuẫn)
    pairs: set = field(default_factory=set)     # {(vùng, loại)} được khẳng định
    pristine: set = field(default_factory=set)  # vùng được khẳng định là không bị sửa
    severities: set = field(default_factory=set)
    oov: set = field(default_factory=set)
    ambiguous: bool = False


def _terms(clause: str):
    R, A, S = set(), set(), set()
    for m in _TERM_RE.finditer(clause):
        kind, val = _LOOKUP[m.group(1)]
        {"R": R, "A": A, "S": S}[kind].add(val)
    return R, A, S


def hard_clauses(text: str) -> list[str]:
    """Mệnh đề tách theo dấu câu mạnh và liên từ đối lập. Dùng cho quét leakage (chặt hơn)."""
    return [p.strip() for p in _CLAUSE_RE.split(_norm(text)) if p and p.strip()]


def clauses(text: str) -> list[str]:
    """Đơn vị để parse khẳng định. Trong mỗi mệnh đề mạnh, tách tiếp theo dấu phẩy rồi gộp lại:
    - phần chỉ có artifact (chưa có vùng) gộp với phần kế tiếp ("a blending seam, visible on the mouth");
    - phần chỉ có vùng, không có từ pristine/phủ định, đứng sau một phần khẳng định (vùng + artifact) thì
      là phần tiếp của danh sách ("seam on the mouth, nose and eyes") → gộp vào phần trước."""
    out = []
    for hc in hard_clauses(text):
        units, carry = [], ""
        for part in (p.strip() for p in hc.split(",")):
            if not part:
                continue
            cur = (carry + " " + part).strip() if carry else part
            R, A, _ = _terms(cur)
            if A and not R:
                carry = cur
                continue
            carry = ""
            if units and R and not A and not _PRIS_RE.search(cur) and not _NEG_RE.search(cur):
                pR, pA, _ = _terms(units[-1])
                if pR and pA and not _NEG_RE.search(units[-1]):
                    units[-1] += " " + cur
                    continue
            units.append(cur)
        if carry:
            units.append(carry)
        out += units
    return out


def _verdict(text: str) -> str | None:
    t = _norm(text)
    fake = 0
    for m in _FAKE_RE.finditer(t):
        before = t[max(0, m.start() - 20):m.start()]
        if not _NEG_RE.search(before):
            fake += 1
    real = len(_REAL_RE.findall(t)) + len(re.findall(r"\bnot (manipulated|fake|forged|altered|edited)\b", t))
    if fake and not real:
        return "fake"
    if real and not fake:
        return "real"
    if not fake and not real and re.search(r"\bno (manipulation|forgery|tampering)\b", t):
        return "real"
    return None


def parse_text(text: str) -> Parsed:
    p = Parsed(verdict=_verdict(text))
    p.oov = set(_OOV_RE.findall(_norm(text)))
    for c in clauses(text):
        R, A, S = _terms(c)
        p.severities |= S
        negated = bool(_NEG_RE.search(c))
        if A and R:
            if negated:
                p.pristine |= R
            elif len(A) > 1 and len(R) > 1:
                p.ambiguous = True
            else:
                p.pairs |= {(r, a) for r in R for a in A}
        elif R and (_PRIS_RE.search(c) or negated):
            p.pristine |= R
        elif A and not negated:
            p.ambiguous = True                  # artifact không gắn được vào vùng nào
    return p


def mentions_cell(text: str, region: str, artifact: str) -> bool:
    """Có mệnh đề nào chứa cả vùng và loại của ô (bất kể khẳng định hay phủ định)? Dùng quét leakage."""
    for c in hard_clauses(text):
        R, A, _ = _terms(c)
        if region in R and artifact in A:
            return True
    return False


def qa_mentions_cell(qa: dict, region: str, artifact: str) -> bool:
    Rq, Aq, _ = _terms(_norm(qa["q"]))
    Ra, Aa, _ = _terms(_norm(qa["a"]))
    return region in (Rq | Ra) and artifact in (Aq | Aa)


# ---------------------------------------------------------------- verifier
def manipulated(L1: dict) -> set:
    return {(r, v) for r, v in L1.items() if v not in ("pristine", "ignore")}


def verify(text: str, L0: str, L1: dict, L3: dict) -> tuple[bool, str]:
    p = parse_text(text)
    if p.verdict != L0:
        return False, f"verdict={p.verdict}"
    if p.oov:
        return False, f"oov={sorted(p.oov)}"
    if p.ambiguous:
        return False, "ambiguous"
    exp = manipulated(L1)
    if p.pairs != exp:
        return False, f"pairs={sorted(p.pairs)}"
    bad = p.pristine & {r for r, _ in exp}
    if bad:
        return False, f"pristine_wrong={sorted(bad)}"
    if L0 == "fake":
        if p.severities != {L3["strength_bin"]}:
            return False, f"severity={sorted(p.severities)}"
    elif p.severities:
        return False, "severity_on_real"
    return True, "ok"


# ---------------------------------------------------------------- L4 template
def _join(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def l4_template(L0: str, L1: dict, L3: dict, rng: np.random.Generator, bracket: bool = False) -> str:
    b = (lambda s: f"[{s}]") if bracket else (lambda s: s)
    if L0 == "real":
        return "Real. No manipulation traces in any facial region."
    if not manipulated(L1):
        raise ValueError("ảnh fake không có vùng nào mang nhãn artifact (mẫu phải bị loại ở P4)")
    by_art = {}
    for r, a in sorted(manipulated(L1)):
        by_art.setdefault(a, []).append(r)
    sev = b(str(rng.choice(SEVERITY_SYN[L3["strength_bin"]])))
    parts = []
    for a, regs in by_art.items():
        art = b(str(rng.choice(ARTIFACT_SYN[a])))
        rp = _join([b(str(rng.choice(REGION_SYN[r]))) for r in regs])
        parts.append(f"{sev} {art} on the {rp}")
    s = "Fake. " + "; ".join(parts)
    s = s[:6] + s[6].upper() + s[7:]
    prist = [r for r in C.REGIONS if L1[r] == "pristine"]
    if prist:
        names = [str(rng.choice(REGION_SYN[r])) for r in prist]
        verb = "are" if len(names) > 1 or names[0] in _PLURAL_REGION else "is"
        s += f"; the {_join([b(n) for n in names])} {verb} pristine"
    return s + "."


# ---------------------------------------------------------------- L6 hỏi–đáp
def l6_qa(L0: str, L1: dict, rng: np.random.Generator) -> list[dict]:
    rn = lambda r: str(rng.choice(REGION_SYN[r]))
    qa = [{"type": "verdict", "q": "Is this face real or manipulated?",
           "a": "Manipulated." if L0 == "fake" else "Real."}]
    man = sorted(manipulated(L1))
    prist = [r for r in C.REGIONS if L1[r] == "pristine"]
    n_pos = len(man)
    neg = list(rng.choice(prist, size=min(len(prist), max(n_pos, 2 if L0 == "real" else 1)), replace=False))
    for r, _ in man:
        qa.append({"type": "pos", "q": f"Is the {rn(r)} manipulated?", "a": "Yes."})
    for r in neg:
        qa.append({"type": "neg", "q": f"Is the {rn(r)} manipulated?", "a": "No."})
    for r, a in man:
        qa.append({"type": "artifact", "q": f"What artifact appears on the {rn(r)}?",
                   "a": ARTIFACT_NAME[a].capitalize() + "."})
        others = [x for x in C.ARTIFACTS if x != a]
        a2 = str(rng.choice(others))
        opts = [a, a2] if rng.random() < 0.5 else [a2, a]
        qa.append({"type": "contrast",
                   "q": f"Is the artifact on the {rn(r)} {ARTIFACT_NAME[opts[0]]} or {ARTIFACT_NAME[opts[1]]}?",
                   "a": ARTIFACT_NAME[a].capitalize() + "."})
    if prist:
        r = str(rng.choice(prist))
        qa.append({"type": "artifact", "q": f"What artifact appears on the {rn(r)}?", "a": "None."})
    regs = sorted({r for r, _ in man}, key=C.REGIONS.index)
    qa.append({"type": "locate", "q": "Which region(s) are manipulated?",
               "a": ("The " + _join([REGION_NAME[r] for r in regs]) + ".") if regs else "None."})
    return qa


# ---------------------------------------------------------------- L5: LLM paraphrase
PARAPHRASE_SYSTEM = (
    "You rewrite short forensic descriptions of face images. Rules: keep the verdict (real/fake); keep "
    "every phrase inside [brackets] exactly as written but drop the brackets; do not add any facial region, "
    "artifact, cause, or detail that is not in the input; do not mention regions outside the input; "
    "one or two sentences; output only the rewritten text.")
FEWSHOT = [   # dạng khuyết: không chứa cặp (vùng, loại) nào của lưới
    ("Fake. [SEVERITY] [ARTIFACT] on the [REGION]; the [REGION_2] and [REGION_3] are pristine.",
     "This face is manipulated: there is a SEVERITY ARTIFACT on the REGION, while the REGION_2 and "
     "REGION_3 look pristine."),
    ("Real. No manipulation traces in any facial region.",
     "The face appears genuine, with no manipulation traces in any facial region."),
]


def paraphrase_messages(l4_bracketed: str) -> list[dict]:
    msgs = [{"role": "system", "content": PARAPHRASE_SYSTEM}]
    for a, b in FEWSHOT:
        msgs += [{"role": "user", "content": a}, {"role": "assistant", "content": b}]
    msgs.append({"role": "user", "content": l4_bracketed})
    return msgs


class OpenAICompatLLM:
    """Client cho endpoint /v1/chat/completions. Backend chốt: vLLM (WSL2, xem vllm/serve.sh). CHƯA CHẠY THỬ
    với server thật.

    Tham số sampling gửi TƯỜNG MINH trong mọi request (mặc định = generation_config.json của
    Qwen2.5-7B-Instruct-AWQ): kết quả không phụ thuộc mặc định của server. top_k và repetition_penalty là tham
    số mở rộng của vLLM (server OpenAI chuẩn sẽ bỏ qua).
    """

    def __init__(self, base_url: str, model: str, temperature: float = 0.7, top_p: float = 0.8, top_k: int = 20,
                 repetition_penalty: float = 1.05, max_tokens: int = 120, n: int = 3, timeout: int = 120):
        self.base_url = base_url.rstrip("/")
        self.url = self.base_url + "/chat/completions"
        self.model, self.n, self.timeout = model, n, timeout
        self.sampling = {"temperature": temperature, "top_p": top_p, "top_k": top_k,
                         "repetition_penalty": repetition_penalty, "max_tokens": max_tokens}

    def health(self) -> list[str]:
        """GET /models: trả về danh sách model server đang phục vụ; báo lỗi rõ nếu không kết nối được hoặc sai model."""
        try:
            with urllib.request.urlopen(self.base_url + "/models", timeout=10) as r:
                ids = [m["id"] for m in json.loads(r.read())["data"]]
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"Không kết nối được LLM server {self.base_url} ({type(e).__name__}: {e}).\n"
                             f"  Bật server trong WSL2: bash vllm/serve.sh\n"
                             f"  Hoặc bỏ L5 lượt này: thêm --no-llm") from None
        if self.model not in ids:
            raise SystemExit(f"Server {self.base_url} đang phục vụ {ids}, không có '{self.model}' ([llm].model)")
        return ids

    def _post(self, messages, seed, n, retries: int = 3):
        """Một request; lỗi mạng / timeout / HTTP 5xx → thử lại (chờ 2, 4, 8 s). Lỗi 4xx → ném luôn."""
        import time
        import urllib.error
        body = json.dumps({"model": self.model, "messages": messages, "n": n, "seed": seed,
                           **self.sampling}).encode()
        for attempt in range(retries + 1):
            req = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    out = json.loads(r.read())
                return [c["message"]["content"].strip() for c in out["choices"]]
            except urllib.error.HTTPError as e:
                if e.code < 500 or attempt == retries:
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == retries:
                    raise
            time.sleep(2 ** (attempt + 1))

    def __call__(self, messages: list[dict], seed: int) -> list[str]:
        """Server không hỗ trợ n > 1 (ví dụ Ollama) chỉ trả 1 câu → gọi thêm với seed + k cho đủ n.
        Seed vẫn xác định theo mẫu nên vẫn tái lập được."""
        outs = self._post(messages, seed, self.n)
        k = 1
        while len(outs) < self.n:
            outs += self._post(messages, seed + k, 1)
            k += 1
        return outs[: self.n]

    def card(self) -> dict:
        prompt_blob = json.dumps([PARAPHRASE_SYSTEM, FEWSHOT], ensure_ascii=False)
        return {"base_url": self.base_url, "model": self.model, "revision": self.revision, "n": self.n,
                **self.sampling, "prompt_sha": hashlib.sha256(prompt_blob.encode()).hexdigest()[:12]}

    revision: str | None = None     # gán từ [llm].revision để ghi vào dataset card


def annotate(L0: str, L1: dict, L3: dict, seed: int, llm=None) -> dict:
    """Sinh L4, L5, L6 cho một mẫu. llm=None → bỏ qua L5 (chỉ template + QA)."""
    rng = np.random.default_rng([seed, 3])
    l4 = l4_template(L0, L1, L3, rng)
    ok, why = verify(l4, L0, L1, L3)
    if not ok:
        raise AssertionError(f"template không qua verifier ({why}): {l4}")
    qa = l6_qa(L0, L1, np.random.default_rng([seed, 4]))
    l5, rejects = generate_l5(L0, L1, L3, seed, llm) if llm is not None else ([], [])
    return {"L4": l4, "L5": l5, "L6": qa, "L5_rejects": rejects}


def generate_l5(L0: str, L1: dict, L3: dict, seed: int, llm) -> tuple[list[str], list[dict]]:
    """L5 cho một mẫu: paraphrase L4 (bản có [ngoặc]) rồi chỉ giữ câu qua verifier.
    Chỉ phụ thuộc (nhãn, seed) → kết quả không đổi theo thứ tự chạy hay số luồng."""
    bracketed = l4_template(L0, L1, L3, np.random.default_rng([seed, 3]), bracket=True)
    l5, rejects = [], []
    for cand in llm(paraphrase_messages(bracketed), seed):
        cand = cand.replace("[", "").replace("]", "").strip()
        ok, why = verify(cand, L0, L1, L3)
        (l5.append(cand) if ok else rejects.append({"text": cand, "reason": why}))
    return l5, rejects


class L5Pool:
    """Sinh L5 song song: `concurrency` request đồng thời tới server LLM (thread, vì việc chính là chờ HTTP).

    submit(row, seed) trả về ngay; kết quả ghi vào row["L5"] khi xong. close() chờ hết và trả thống kê.
    Request lỗi sau khi đã retry → row["L5"] = [] và đếm vào errors (không dừng cả lượt render).
    Ollama: phải đặt biến môi trường OLLAMA_NUM_PARALLEL (ví dụ = concurrency) thì mới xử lý song song thật.
    """

    def __init__(self, llm, concurrency: int = 16, log_every: int = 500):
        from concurrent.futures import ThreadPoolExecutor
        import threading
        import time
        self.llm, self.log_every, self.t0 = llm, log_every, time.time()
        self.ex = ThreadPoolExecutor(max_workers=max(1, concurrency), thread_name_prefix="l5")
        self.lock = threading.Lock()
        self.futures = []
        self.stats = {"samples": 0, "done": 0, "generated": 0, "kept": 0, "errors": 0}
        self.reasons: dict[str, int] = {}
        self.error_examples: list[str] = []

    def submit(self, row: dict, seed: int):
        self.stats["samples"] += 1
        self.futures.append(self.ex.submit(self._job, row, seed))

    def _job(self, row, seed):
        import time
        try:
            l5, rejects = generate_l5(row["L0"], row["L1"], row["L3"], seed, self.llm)
            err = None
        except Exception as e:  # noqa: BLE001 — lỗi mạng/server sau khi đã retry
            l5, rejects, err = [], [], f"{type(e).__name__}: {e}"[:200]
        row["L5"] = l5
        with self.lock:
            s = self.stats
            s["done"] += 1
            s["kept"] += len(l5)
            s["generated"] += len(l5) + len(rejects)
            if err:
                s["errors"] += 1
                if len(self.error_examples) < 10:
                    self.error_examples.append(err)
            for rj in rejects:
                k = rj["reason"].split("=")[0]
                self.reasons[k] = self.reasons.get(k, 0) + 1
            if s["done"] % self.log_every == 0:
                dt = time.time() - self.t0
                print(f"  L5: {s['done']}/{s['samples']} mẫu, {s['done'] / dt:.1f} mẫu/s, "
                      f"giữ {s['kept']}/{max(s['generated'], 1)} câu, lỗi {s['errors']}", flush=True)

    def close(self) -> dict:
        import time
        for f in self.futures:
            f.result()
        self.ex.shutdown()
        s = dict(self.stats)
        s["keep_rate"] = round(s["kept"] / max(s["generated"], 1), 4)
        s["reasons"] = dict(sorted(self.reasons.items(), key=lambda x: -x[1]))
        s["error_examples"] = self.error_examples
        s["sec"] = round(time.time() - self.t0, 1)
        s["llm"] = self.llm.card() if hasattr(self.llm, "card") else str(self.llm)
        return s


# ---------------------------------------------------------------- vệ sinh split
def train_text_for_split(ann: dict, pair: str | None, split, L1: dict) -> dict | None:
    """Text được phép dùng để train ở `split`: ảnh phải là real hoặc thuộc ô seen, và nhãn L1 không chứa ô
    unseen nào (mask tràn); bỏ mọi câu/QA nhắc tới ô unseen (ví dụ lựa chọn sai trong câu contrast).
    Trả về None nếu ảnh không dùng được."""
    if pair is not None and split.status(pair) != "seen":
        return None
    if not split.train_ok(L1, pair):
        return None
    unseen = split.unseen_cells()
    leak = lambda t: any(mentions_cell(t, r, a) for r, a in unseen)
    qa_leak = lambda q: any(qa_mentions_cell(q, r, a) for r, a in unseen)
    return {"L4": None if leak(ann["L4"]) else ann["L4"],
            "L5": [t for t in ann["L5"] if not leak(t)],
            "L6": [q for q in ann["L6"] if not qa_leak(q)]}
