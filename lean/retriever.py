"""Zero-GPU BM25 + math-identifier retriever over official Mathlib4 v4.9.0 declarations."""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import re
from typing import Any

from lean.parser import strip_comments

DEFAULT_MATHLIB4_ROOT = Path(
    "/Users/bryangonzales/.gemini/antigravity/brain/"
    "0dd1ea6f-55a9-442b-a3e1-e085f2996902/scratch/mathlib4-4.9.0/Mathlib"
)

DEFAULT_INDEX_PATH = (
    Path(__file__).resolve().parent.parent / "datasets" / "mathlib4_index" / "declarations.jsonl"
)

DEFAULT_MODULES: tuple[str, ...] = (
    "Analysis",
    "Topology",
    "LinearAlgebra",
    "Algebra/Module",
    "Algebra/Polynomial",
    "Algebra/BigOperators",
    "Data/Matrix",
    "MeasureTheory/Integral",
    "Order",
    "Data/Real",
    "Data/Complex",
    "Data/Finset",
)

_DECL_HEAD_RE = re.compile(
    r"^(?P<mods>(?:(?:private|protected|noncomputable|scoped|irreducible|unsafe|partial)\s+)*)"
    r"(?P<kind>theorem|lemma|def)\s+(?P<name>[\w']+(?:\.[\w']+)*)\b"
)

_TOP_STOP_RE = re.compile(
    r"^(?:@\[|private\b|protected\b|noncomputable\b|scoped\b|irreducible\b|unsafe\b|partial\b|"
    r"theorem\b|lemma\b|def\b|abbrev\b|instance\b|class\b|structure\b|inductive\b|example\b|"
    r"axiom\b|section\b|namespace\b|end\b|variable\b|open\b|universe\b|attribute\b|local\b|"
    r"macro\b|notation\b|infix|prefix|postfix|syntax\b|elab\b|/--|/-!|#)"
)

_IDENT_RE = re.compile(r"[A-Za-z_][\w']*(?:\.[A-Za-z_][\w']*)*")
_CAMEL_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|[^A-Za-z]|$)|\d+")
_NESTED_APP_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_'.]*)\s*\(\s*([A-Za-z_][A-Za-z0-9_'.]*)\b"
)
_TYPECLASS_BRACKET_RE = re.compile(r"\[([^\]]+)\]")

_STOPWORDS = frozenset(
    {
        "of",
        "to",
        "in",
        "on",
        "by",
        "at",
        "is",
        "be",
        "or",
        "if",
        "as",
        "an",
        "the",
        "for",
        "and",
        "with",
        "from",
        "that",
        "this",
        "then",
        "than",
        "such",
        "let",
        "fun",
        "have",
        "show",
        "prove",
        "type",
        "mathlib",
        "aesop",
        "import",
        "open",
        "set",
        "option",
        "maxheartbeats",
        "theorem",
        "lemma",
        "def",
        "sorry",
        "true",
        "false",
    }
)

_DOMAIN_ALIASES: dict[str, tuple[str, ...]] = {
    "analysis": (
        "mathlib.analysis",
        "mathlib.measuretheory.integral",
        "mathlib.data.real",
        "mathlib.data.complex",
    ),
    "linalg": (
        "mathlib.linearalgebra",
        "mathlib.algebra.module",
        "mathlib.algebra.polynomial",
        "mathlib.data.matrix",
    ),
    "linear_algebra": (
        "mathlib.linearalgebra",
        "mathlib.algebra.module",
        "mathlib.algebra.polynomial",
        "mathlib.data.matrix",
    ),
    "linearalgebra": (
        "mathlib.linearalgebra",
        "mathlib.algebra.module",
        "mathlib.algebra.polynomial",
        "mathlib.data.matrix",
    ),
    "topology": ("mathlib.topology",),
    "order": ("mathlib.order",),
    "matrix": ("mathlib.data.matrix", "mathlib.linearalgebra.matrix"),
    "polynomial": ("mathlib.algebra.polynomial", "mathlib.analysis.complex.polynomial"),
    "module": ("mathlib.algebra.module", "mathlib.linearalgebra"),
    "integral": ("mathlib.measuretheory.integral",),
    "measure": ("mathlib.measuretheory",),
    "real": ("mathlib.data.real", "mathlib.analysis"),
    "complex": ("mathlib.data.complex", "mathlib.analysis.complex"),
    "finset": ("mathlib.data.finset", "mathlib.algebra.bigoperators"),
    "algebra": (
        "mathlib.algebra",
        "mathlib.linearalgebra",
        "mathlib.data.matrix",
        "mathlib.data.finset",
    ),
}

_UNICODE_OP_EXPANSIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("∑'", ("tsum", "summable", "hasSum")),
    ("∑", ("sum", "finset")),
    ("∏", ("prod", "finset")),
    ("∫", ("intervalintegral", "integral", "intervalintegrable")),
    ("⨆", ("isup", "csup")),
    ("⨅", ("iinf", "cinf")),
    ("⊔", ("sup",)),
    ("⊓", ("inf",)),
    ("•", ("smul",)),
    ("𝓝", ("nhds",)),
    ("→ₗ", ("linearmap",)),
    ("≃ₗ", ("linearequiv",)),
    ("ᵀ", ("transpose",)),
)

_ZH_EN_GLOSSARY: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("伴随", ("adjugate", "matrix.adjugate")),
    ("行列式", ("det", "matrix.det")),
    ("特征多项式", ("charpoly", "matrix.charpoly")),
    ("迹", ("trace", "matrix.trace")),
    ("子空间", ("submodule",)),
    ("补空间", ("iscompl", "exists_iscompl", "submodule.exists_iscompl")),
    ("正交", ("orthogonal", "inner")),
    ("基扩张", ("basis", "extend")),
    ("一致连续", ("uniformcontinuouson", "uniformcontinuous")),
    ("一致收敛", ("tendstouniformlyon", "tendstouniformly")),
    ("中值", ("exists_deriv_eq_slope", "exists_hasderivat_eq_slope")),
    ("介值", ("intermediate_value_icc", "intermediate_value")),
    ("可积", ("intervalintegrable", "intervalintegral")),
    ("上确界", ("islub", "csup", "bddabove")),
    ("下确界", ("isglb", "cinf", "bddbelow")),
    ("单调", ("monotone", "antitone")),
    ("子列", ("subseq", "strictmono")),
)

_TOKEN_SPLIT_CACHE: dict[str, tuple[str, ...]] = {}
_RETRIEVER_CACHE: dict[tuple[str, int], MathlibRetriever] = {}


def _infer_domain(rel_path: str) -> str:
    if rel_path.startswith(("LinearAlgebra/", "Data/Matrix/", "Algebra/Module/", "Algebra/Polynomial/")):
        return "linear_algebra"
    if rel_path.startswith(("Analysis/", "MeasureTheory/", "Data/Real/", "Data/Complex/")):
        return "analysis"
    if rel_path.startswith("Topology/"):
        return "topology"
    if rel_path.startswith("Order/"):
        return "order"
    return "algebra"


def _strip_leading_attributes(text: str) -> tuple[str, str]:
    """Strip leading ``@[...]`` attributes (single or multi-line), returning ``(attrs_text, rest)``."""
    s = text.lstrip()
    attrs: list[str] = []
    while s.startswith("@["):
        depth = 0
        i = 1
        n = len(s)
        while i < n:
            if s[i] == "[":
                depth += 1
            elif s[i] == "]":
                depth -= 1
                if depth == 0:
                    attrs.append(s[: i + 1])
                    s = s[i + 1 :].lstrip()
                    break
            i += 1
        else:
            break
    return " ".join(attrs), s


def _find_signature_end(clean_decl: str, start_pos: int) -> int:
    """Find where a declaration signature ends (top-level ``:=``, ``where``, or ``|`` match arm)."""
    n = len(clean_decl)
    i = start_pos
    depth = 0
    pending_lets = 0
    in_str = False
    openers = "([{⟨"
    closers = ")]}⟩"

    while i < n:
        ch = clean_decl[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch in openers:
            depth += 1
            i += 1
            continue
        if ch in closers:
            depth = max(0, depth - 1)
            i += 1
            continue

        if depth == 0:
            if clean_decl.startswith(":=", i):
                if pending_lets > 0:
                    pending_lets -= 1
                    i += 2
                    continue
                return i
            if ch == "\n":
                m_arm = re.match(r"\n[ \t]*\|(?![|])", clean_decl[i:])
                if m_arm:
                    return i
            prev_ok = i == 0 or not (clean_decl[i - 1].isalnum() or clean_decl[i - 1] in "_'.")
            if prev_ok:
                if clean_decl.startswith("where", i):
                    end_w = i + 5
                    if end_w >= n or not (clean_decl[end_w].isalnum() or clean_decl[end_w] in "_'."):
                        return i
                for kw in ("let", "have"):
                    if clean_decl.startswith(kw, i):
                        end_kw = i + len(kw)
                        if end_kw < n and not (
                            clean_decl[end_kw].isalnum() or clean_decl[end_kw] in "_'."
                        ):
                            pending_lets += 1
                            i = end_kw - 1
                            break
        i += 1
    return n


def _clean_docstring(raw_doc: str) -> str:
    s = raw_doc.strip()
    if s.startswith("/--"):
        s = s[3:]
    if s.endswith("-/"):
        s = s[:-2]
    s = re.sub(r"\s+", " ", s).strip()
    return s[:360]


def _extract_scope_types(vars_stack: list[list[str]]) -> str:
    seen: dict[str, None] = {}
    for frame_vars in vars_stack:
        for v_decl in frame_vars:
            for bracket in _TYPECLASS_BRACKET_RE.findall(v_decl):
                for m in _IDENT_RE.finditer(bracket):
                    tok = m.group(0)
                    if tok[0].isupper() and len(tok) > 2:
                        seen[tok] = None
    return " ".join(seen.keys())


def parse_mathlib_file(lean_path: Path, mathlib_root: Path) -> list[dict[str, Any]]:
    """Parse public ``theorem``, ``lemma``, and ``def`` declarations from a Mathlib4 ``.lean`` file."""
    text = lean_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    rel_path = lean_path.relative_to(mathlib_root).as_posix()
    if rel_path.endswith(".lean"):
        mod_body = rel_path[: -len(".lean")].replace("/", ".")
    else:
        mod_body = rel_path.replace("/", ".")
    module_name = f"Mathlib.{mod_body}"
    domain = _infer_domain(rel_path)

    # Frame tuple: (kind: 'root'|'ns'|'sec', name: str, opens: list[str], vars: list[str])
    stack: list[tuple[str, str, list[str], list[str]]] = [("root", "", [], [])]
    decls: list[dict[str, Any]] = []

    i = 0
    n = len(lines)
    comment_depth = 0
    last_doc = ""
    pending_attr_lines: list[str] = []
    attr_bracket_balance = 0

    while i < n:
        ln = lines[i]
        s = ln.strip()

        if comment_depth > 0:
            comment_depth += s.count("/-") - s.count("-/")
            if comment_depth < 0:
                comment_depth = 0
            i += 1
            continue

        # Multi-line leading @[...] attribute accumulation
        if attr_bracket_balance > 0:
            pending_attr_lines.append(s)
            attr_bracket_balance += s.count("[") - s.count("]")
            if attr_bracket_balance <= 0:
                attr_bracket_balance = 0
            i += 1
            continue

        if s.startswith("/--"):
            doc_buf = [ln]
            balance = s.count("/-") - s.count("-/")
            while balance > 0 and i + 1 < n:
                i += 1
                doc_buf.append(lines[i])
                balance += lines[i].count("/-") - lines[i].count("-/")
            last_doc = _clean_docstring("\n".join(doc_buf))
            i += 1
            continue

        if s.startswith("/-"):
            balance = s.count("/-") - s.count("-/")
            if balance > 0:
                comment_depth = balance
            last_doc = ""
            pending_attr_lines.clear()
            i += 1
            continue

        if not s or s.startswith("--"):
            i += 1
            continue

        if not ln[0].isspace():
            # Standalone attribute line(s) preceding a declaration
            if s.startswith("@["):
                bal = s.count("[") - s.count("]")
                # Check if the declaration itself starts on the same line after `@[...]`
                attrs_inline, after_attr = _strip_leading_attributes(s)
                if bal <= 0 and not after_attr:
                    pending_attr_lines.append(attrs_inline)
                    i += 1
                    continue
                if bal > 0:
                    pending_attr_lines.append(s)
                    attr_bracket_balance = bal
                    i += 1
                    continue

            if s.startswith("namespace "):
                ns_target = strip_comments(s[len("namespace ") :]).strip().split()[0]
                for seg in ns_target.split("."):
                    if seg:
                        stack.append(("ns", seg, [], []))
                last_doc = ""
                pending_attr_lines.clear()
                i += 1
                continue

            if s == "section" or s.startswith("section "):
                sec_rest = strip_comments(s[len("section") :]).strip()
                sec_name = sec_rest.split()[0] if sec_rest else ""
                for seg in (sec_name.split(".") if sec_name else [""]):
                    stack.append(("sec", seg, [], []))
                last_doc = ""
                pending_attr_lines.clear()
                i += 1
                continue

            if s == "end" or s.startswith("end "):
                end_rest = strip_comments(s[len("end") :]).strip()
                end_name = end_rest.split()[0] if end_rest else ""
                segs = list(reversed(end_name.split("."))) if end_name else [""]
                for _ in segs:
                    if len(stack) > 1:
                        stack.pop()
                last_doc = ""
                pending_attr_lines.clear()
                i += 1
                continue

            if s.startswith("open "):
                clean_open = strip_comments(s).strip()
                if not clean_open.endswith(" in") and " in " not in clean_open:
                    open_body = clean_open[len("open ") :]
                    if open_body.startswith("scoped "):
                        open_body = open_body[len("scoped ") :]
                    for tok in open_body.split():
                        if tok[0].isalpha() and "(" not in tok:
                            stack[-1][2].append(tok)
                last_doc = ""
                pending_attr_lines.clear()
                i += 1
                continue

            if s.startswith(("variable ", "variable(", "variable{", "variable[")):
                var_buf = [ln]
                j = i + 1
                while j < n and lines[j] and lines[j][0].isspace() and lines[j].strip():
                    var_buf.append(lines[j])
                    j += 1
                stack[-1][3].append(strip_comments("\n".join(var_buf)))
                last_doc = ""
                pending_attr_lines.clear()
                i = j
                continue

            # Candidate declaration start
            inline_attrs, decl_after_attrs = _strip_leading_attributes(s)
            all_attrs = " ".join(pending_attr_lines + ([inline_attrs] if inline_attrs else []))
            m_decl = _DECL_HEAD_RE.match(decl_after_attrs)
            if m_decl:
                mods = m_decl.group("mods") or ""
                kind = m_decl.group("kind")
                raw_name = m_decl.group("name")

                decl_buf = [ln]
                j = i + 1
                while j < n:
                    nxt = lines[j]
                    ns = nxt.strip()
                    if ns and not nxt[0].isspace() and _TOP_STOP_RE.match(ns):
                        break
                    decl_buf.append(nxt)
                    j += 1

                is_private_or_deprecated = (
                    "private" in mods
                    or "unsafe" in mods
                    or "deprecated" in all_attrs.lower()
                    or raw_name.startswith("_")
                )
                if not is_private_or_deprecated:
                    raw_decl = "\n".join(decl_buf)
                    clean_decl = strip_comments(raw_decl)
                    _, clean_body = _strip_leading_attributes(clean_decl)
                    m_clean = _DECL_HEAD_RE.match(clean_body)
                    if m_clean:
                        sig_end = _find_signature_end(clean_body, m_clean.end())
                        sig_raw = clean_body[m_clean.end() : sig_end]
                        sig = re.sub(r"\s+", " ", sig_raw).strip()
                        if sig and len(sig) <= 520:
                            if raw_name.startswith("_root_."):
                                full_name = raw_name[len("_root_.") :]
                            else:
                                ns_parts = [seg for k, seg, _, _ in stack if k == "ns" and seg]
                                full_name = (
                                    ".".join(ns_parts + [raw_name]) if ns_parts else raw_name
                                )
                            opens_active = list(
                                dict.fromkeys(op for _, _, ops, _ in stack for op in ops)
                            )
                            scope_types = _extract_scope_types([vs for _, _, _, vs in stack])
                            rec_item: dict[str, Any] = {
                                "full_name": full_name,
                                "kind": kind,
                                "signature": sig,
                                "module": module_name,
                                "docstring": last_doc,
                                "domain": domain,
                            }
                            if scope_types:
                                rec_item["scope_types"] = scope_types[:160]
                            decls.append(rec_item)

                last_doc = ""
                pending_attr_lines.clear()
                i = j
                continue

            last_doc = ""
            pending_attr_lines.clear()
        i += 1

    return decls


def build_declarations_index(
    mathlib_root: Path,
    out_jsonl_path: Path,
    *,
    modules: tuple[str, ...] = DEFAULT_MODULES,
) -> list[dict[str, Any]]:
    """Scan ``mathlib_root`` across ``modules`` and write ``declarations.jsonl``."""
    root = Path(mathlib_root)
    if (root / "Mathlib").is_dir() and not (root / "Analysis").is_dir():
        root = root / "Mathlib"
    if not root.is_dir():
        raise FileNotFoundError(f"Mathlib4 root directory not found: {root}")

    seen_files: set[Path] = set()
    lean_files: list[Path] = []
    for mod in modules:
        target = root / mod
        if target.is_file() and target.suffix == ".lean":
            if target not in seen_files:
                seen_files.add(target)
                lean_files.append(target)
        elif target.is_dir():
            for fp in sorted(target.rglob("*.lean")):
                if fp not in seen_files:
                    seen_files.add(fp)
                    lean_files.append(fp)

    records: list[dict[str, Any]] = []
    seen_decls: set[tuple[str, str]] = set()
    for fp in lean_files:
        for rec in parse_mathlib_file(fp, root):
            key = (rec["full_name"], rec["module"])
            if key not in seen_decls:
                seen_decls.add(key)
                records.append(rec)

    out_jsonl_path = Path(out_jsonl_path)
    out_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
    return records


def _split_identifier(ident: str) -> tuple[str, ...]:
    cached = _TOKEN_SPLIT_CACHE.get(ident)
    if cached is not None:
        return cached

    cleaned = ident.strip("'")
    if not cleaned:
        _TOKEN_SPLIT_CACHE[ident] = ()
        return ()

    out: list[str] = []
    low_full = cleaned.lower()
    if len(low_full) >= 2 and low_full not in _STOPWORDS:
        out.append(low_full)

    dot_parts = cleaned.split(".")
    if len(dot_parts) > 1:
        for dp in dot_parts:
            dp_clean = dp.strip("'")
            dp_low = dp_clean.lower()
            if len(dp_low) >= 2 and dp_low not in _STOPWORDS:
                out.append(dp_low)
    else:
        dot_parts = [cleaned]

    for dp in dot_parts:
        snake_parts = dp.split("_")
        if len(snake_parts) > 1:
            for sp in snake_parts:
                sp_low = sp.strip("'").lower()
                if len(sp_low) >= 2 and sp_low not in _STOPWORDS:
                    out.append(sp_low)
        for sp in snake_parts:
            sp_clean = sp.strip("'")
            if not sp_clean:
                continue
            camel_parts = _CAMEL_RE.findall(sp_clean)
            if len(camel_parts) > 1:
                for cp in camel_parts:
                    cp_low = cp.lower()
                    if len(cp_low) >= 3 and cp_low not in _STOPWORDS:
                        out.append(cp_low)

    res = tuple(out)
    _TOKEN_SPLIT_CACHE[ident] = res
    return res


def _tokenize_weighted_fields(rec: dict[str, Any]) -> tuple[dict[str, float], float]:
    tf: dict[str, float] = {}

    # 1. Full name & short declaration name (highest signal)
    full_name = rec["full_name"]
    for tok in _split_identifier(full_name):
        tf[tok] = tf.get(tok, 0.0) + 3.2
    short_name = full_name.rsplit(".", 1)[-1].strip("'").lower()
    if len(short_name) >= 2:
        tf[short_name] = tf.get(short_name, 0.0) + 2.5

    # 2. Signature tokens + Unicode math operators
    sig = rec["signature"]
    for m in _IDENT_RE.finditer(sig):
        for tok in _split_identifier(m.group(0)):
            tf[tok] = tf.get(tok, 0.0) + 1.4
    for sym, exps in _UNICODE_OP_EXPANSIONS:
        if sym in sig:
            for tok in exps:
                tf[tok.lower()] = tf.get(tok.lower(), 0.0) + 1.0

    # 3. Docstring tokens
    doc = rec.get("docstring", "")
    if doc:
        for m in _IDENT_RE.finditer(doc):
            for tok in _split_identifier(m.group(0)):
                tf[tok] = tf.get(tok, 0.0) + 0.9

    # 4. Module path & enclosing variable typeclasses
    mod = rec.get("module", "")
    if mod.startswith("Mathlib."):
        mod = mod[len("Mathlib.") :]
    for m in _IDENT_RE.finditer(mod):
        for tok in _split_identifier(m.group(0)):
            tf[tok] = tf.get(tok, 0.0) + 0.45

    scope_types = rec.get("scope_types", "")
    if scope_types:
        for m in _IDENT_RE.finditer(scope_types):
            for tok in _split_identifier(m.group(0)):
                tf[tok] = tf.get(tok, 0.0) + 0.35

    doc_len = sum(tf.values()) or 1.0
    return tf, doc_len


def _clean_query_text(query: str) -> str:
    """Strip standard Lean boilerplate lines and benchmark problem IDs from a query."""
    cleaned_lines: list[str] = []
    for ln in query.splitlines():
        s = ln.strip()
        if s.startswith(("import ", "set_option ", "open ")):
            continue
        cleaned_lines.append(ln)
    s = "\n".join(cleaned_lines)
    s = re.sub(r"\b(?:pz|wb|cmc)_ch\d+_\d+\b", " ", s)
    s = re.sub(r":=\s*by\s+sorry\b", " ", s)
    return s


_COMMON_OPEN_PREFIXES = frozenset(
    {"filter", "set", "finset", "real", "nat", "int", "complex", "function", "prod", "list"}
)


def _extract_query_weights(query: str) -> tuple[dict[str, float], set[str]]:
    cleaned = _clean_query_text(query)
    q_weights: dict[str, float] = {}
    exact_idents: set[str] = set()

    for m in _IDENT_RE.finditer(cleaned):
        raw_ident = m.group(0)
        low_ident = raw_ident.strip("'").lower()
        if "." in raw_ident and len(low_ident) >= 4:
            prefix = low_ident.split(".", 1)[0]
            if prefix not in _COMMON_OPEN_PREFIXES:
                exact_idents.add(low_ident)
                q_weights[low_ident] = q_weights.get(low_ident, 0.0) + 2.4
            else:
                q_weights[low_ident] = q_weights.get(low_ident, 0.0) + 0.5
        for tok in _split_identifier(raw_ident):
            q_weights[tok] = q_weights.get(tok, 0.0) + 1.0

    # Nested function composition heuristic: `f (g x)` -> Mathlib naming convention `f_g`
    for m in _NESTED_APP_RE.finditer(cleaned):
        outer = m.group(1).rsplit(".", 1)[-1].strip("'").lower()
        inner = m.group(2).rsplit(".", 1)[-1].strip("'").lower()
        if (
            len(outer) >= 3
            and len(inner) >= 3
            and outer not in _STOPWORDS
            and inner not in _STOPWORDS
            and outer not in {"fin", "matrix"}
        ):
            compound = f"{outer}_{inner}"
            q_weights[compound] = q_weights.get(compound, 0.0) + 3.5
            exact_idents.add(compound)

    # Unicode Lean operator expansions
    for sym, exps in _UNICODE_OP_EXPANSIONS:
        if sym in cleaned:
            for tok in exps:
                low_t = tok.lower()
                q_weights[low_t] = q_weights.get(low_t, 0.0) + 1.4

    # Bilingual ZH/EN mathematical concept glossary
    for zh_term, exps in _ZH_EN_GLOSSARY:
        if zh_term in cleaned:
            for tok in exps:
                low_t = tok.lower()
                q_weights[low_t] = q_weights.get(low_t, 0.0) + 2.2
                if "." in low_t or "_" in low_t:
                    exact_idents.add(low_t)

    low_q = cleaned.lower()

    # Structural concept bridge 1: Subspace / lattice complement (`U ⊔ W = ⊤ ∧ U ⊓ W = ⊥` or `⊕`)
    has_lattice_compl = ("⊔" in cleaned and "⊓" in cleaned) or (
        "⊤" in cleaned and "⊥" in cleaned and "submodule" in low_q
    )
    has_text_compl = (
        "⊕" in cleaned
        or "\\oplus" in low_q
        or "补空间" in cleaned
        or ("complement" in low_q and ("subspace" in low_q or "submodule" in low_q))
    )
    if has_lattice_compl or has_text_compl:
        for tok, boost in (
            ("submodule.exists_iscompl", 4.5),
            ("exists_iscompl", 3.8),
            ("iscompl", 3.0),
            ("iscompl_iff", 2.4),
            ("codisjoint", 1.5),
            ("disjoint", 1.5),
        ):
            q_weights[tok] = q_weights.get(tok, 0.0) + boost
            if "." in tok or "_" in tok:
                exact_idents.add(tok)

    # Structural concept bridge 2: Monotone / Antitone sequence + subsequence limit
    has_mono = "monotone" in low_q or "antitone" in low_q or "单调" in cleaned
    has_subseq = (
        "strictmono" in low_q
        or "subseq" in low_q
        or "subsequence" in low_q
        or "子列" in cleaned
        or ("∘" in cleaned and "tendsto" in low_q)
    )
    if has_mono and has_subseq:
        for tok, boost in (
            ("tendsto_iff_tendsto_subseq_of_monotone", 4.2),
            ("tendsto_iff_tendsto_subseq_of_antitone", 2.0),
            ("strictmono.tendsto_attop", 2.8),
            ("subseq", 2.4),
        ):
            q_weights[tok] = q_weights.get(tok, 0.0) + boost
            if "." in tok or "_" in tok:
                exact_idents.add(tok)

    return q_weights, exact_idents


def _compile_domain_prefixes(domains: tuple[str, ...] | list[str] | set[str]) -> tuple[str, ...]:
    prefixes: list[str] = []
    for raw in domains:
        d = raw.strip().lower()
        if not d:
            continue
        if d in _DOMAIN_ALIASES:
            prefixes.extend(_DOMAIN_ALIASES[d])
            continue
        norm = d.replace("/", ".")
        if not norm.startswith("mathlib."):
            prefixes.append(f"mathlib.{norm}")
        prefixes.append(norm)
    return tuple(dict.fromkeys(prefixes))


class MathlibRetriever:
    """Fast local BM25 + math-identifier retriever over Mathlib4 v4.9.0 declarations."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        *,
        k1: float = 1.5,
        b: float = 0.72,
    ) -> None:
        self.records = records
        self.k1 = k1
        self.b = b
        self.n_docs = len(records)

        self._postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        self._doc_lens: list[float] = [1.0] * self.n_docs
        self._full_names_low: list[str] = [""] * self.n_docs
        self._short_names_low: list[str] = [""] * self.n_docs
        self._modules_low: list[str] = [""] * self.n_docs

        total_len = 0.0
        for doc_id, rec in enumerate(records):
            fn_low = rec["full_name"].lower()
            self._full_names_low[doc_id] = fn_low
            self._short_names_low[doc_id] = fn_low.rsplit(".", 1)[-1]
            self._modules_low[doc_id] = rec.get("module", "").lower()

            tf, dlen = _tokenize_weighted_fields(rec)
            self._doc_lens[doc_id] = dlen
            total_len += dlen
            for term, weight in tf.items():
                self._postings[term].append((doc_id, weight))

        self._avgdl = (total_len / self.n_docs) if self.n_docs > 0 else 1.0
        self._idf: dict[str, float] = {}
        for term, plist in self._postings.items():
            df = len(plist)
            self._idf[term] = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    @classmethod
    def build_or_load(
        cls,
        index_path: Path | str = DEFAULT_INDEX_PATH,
        mathlib_root: Path | str | None = None,
    ) -> MathlibRetriever:
        """Load prebuilt ``declarations.jsonl`` if present, otherwise build it from ``mathlib_root``."""
        idx_path = Path(index_path).resolve()
        if not idx_path.exists():
            src_root = Path(mathlib_root) if mathlib_root is not None else DEFAULT_MATHLIB4_ROOT
            build_declarations_index(src_root, idx_path)

        mtime_ns = idx_path.stat().st_mtime_ns
        cache_key = (str(idx_path), mtime_ns)
        cached = _RETRIEVER_CACHE.get(cache_key)
        if cached is not None:
            return cached

        records: list[dict[str, Any]] = []
        with idx_path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    records.append(json.loads(s))

        retriever = cls(records)
        _RETRIEVER_CACHE[cache_key] = retriever
        return retriever

    def retrieve(
        self,
        query: str,
        top_k: int = 15,
        domains: tuple[str, ...] | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve top-K Mathlib4 v4.9.0 declarations matching ``query``."""
        if not query or not query.strip() or self.n_docs == 0 or top_k <= 0:
            return []

        q_weights, exact_idents = _extract_query_weights(query)
        if not q_weights:
            return []

        allowed_prefixes = _compile_domain_prefixes(domains) if domains else ()
        scores: dict[int, float] = {}
        k1 = self.k1
        b = self.b
        avgdl = self._avgdl
        doc_lens = self._doc_lens

        for term, q_w in q_weights.items():
            plist = self._postings.get(term)
            if not plist:
                continue
            idf = self._idf[term] * q_w
            for doc_id, tf in plist:
                denom = tf + k1 * (1.0 - b + b * (doc_lens[doc_id] / avgdl))
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * (tf * (k1 + 1.0)) / denom

        if not scores:
            return []

        # Apply exact dotted/compound identifier bonuses & optional domain filter
        filtered: list[tuple[float, int]] = []
        for doc_id, base_score in scores.items():
            if allowed_prefixes:
                mod_low = self._modules_low[doc_id]
                rec_dom = self.records[doc_id].get("domain", "").lower()
                if not (
                    any(mod_low.startswith(pref) or pref in mod_low for pref in allowed_prefixes)
                    or any(d.strip().lower() == rec_dom for d in (domains or ()))
                ):
                    continue

            bonus = 0.0
            fn_low = self._full_names_low[doc_id]
            sn_low = self._short_names_low[doc_id]
            rec = self.records[doc_id]
            is_thm = rec["kind"] in ("theorem", "lemma")
            if fn_low in exact_idents:
                bonus += 18.0 if is_thm else 4.0
            elif sn_low in exact_idents:
                bonus += 13.0 if is_thm else 3.0

            kind_mult = 1.0 if is_thm else 0.78
            # Slight preference for theorems/lemmas with concise general signatures
            sig_len = len(rec["signature"])
            conciseness = 1.0 / (1.0 + max(0, sig_len - 180) / 600.0)
            final_score = (base_score + bonus) * kind_mult * conciseness
            filtered.append((final_score, doc_id))

        filtered.sort(key=lambda pair: pair[0], reverse=True)
        hits: list[dict[str, Any]] = []
        for score, doc_id in filtered[:top_k]:
            rec = self.records[doc_id]
            hits.append(
                {
                    "full_name": rec["full_name"],
                    "kind": rec["kind"],
                    "signature": rec["signature"],
                    "module": rec["module"],
                    "docstring": rec.get("docstring", ""),
                    "score": round(score, 4),
                }
            )
        return hits

    @staticmethod
    def format_for_prompt(hits: list[dict[str, Any]]) -> str:
        """Format retrieved Mathlib4 v4.9.0 declarations as a concise reference block for prompts."""
        if not hits:
            return ""
        lines = ["-- Relevant Mathlib4 v4.9.0 declarations (verified signatures):"]
        for h in hits:
            mod = h.get("module", "Mathlib")
            doc = (h.get("docstring") or "").strip()
            if doc:
                short_doc = doc if len(doc) <= 140 else doc[:137] + "..."
                lines.append(f"-- [{mod}] {short_doc}")
            else:
                lines.append(f"-- [{mod}]")
            sig = h.get("signature", "").strip()
            prefix = f"{h.get('kind', 'theorem')} {h['full_name']}"
            lines.append(f"{prefix} {sig}".strip())
        return "\n".join(lines)
