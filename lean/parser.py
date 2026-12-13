"""Single source of truth for Lean 4 code extraction, header binding, anti-cheat, and CoT checks.

Zero heavy dependencies (pure Python stdlib) so data, SFT, RL reward, and evaluation modules can
all import from ``lean.parser`` without loading PyTorch, vLLM, or veRL.
"""

from __future__ import annotations

import re
import textwrap

BANNED_RE = re.compile(
    r"\b(?:sorry|admit|axiom|unsafe|implemented_by|extern|partial)\b",
    flags=re.MULTILINE,
)

_RAW_LEAN_PREFIXES = (
    "import ",
    "set_option ",
    "open ",
    "universe ",
    "variable ",
    "section",
    "namespace ",
    "@[",
    "noncomputable ",
    "private ",
    "protected ",
    "lemma ",
    "def ",
    "abbrev ",
    "axiom ",
    "unsafe ",
    "partial ",
    "theorem ",
)

_TOP_LEVEL_CMD_RE = re.compile(
    r"^(?:@\[|private\b|protected\b|noncomputable\b|theorem\b|lemma\b|def\b|abbrev\b|"
    r"instance\b|class\b|structure\b|inductive\b|example\b|axiom\b|unsafe\b|partial\b|"
    r"section\b|namespace\b|end\b|variable\b|open\b|universe\b|set_option\b|#)"
)


def strip_comments(code: str) -> str:
    """Strip Lean 4 line comments (``-- ...``) and nested block comments (``/- ... -/``).

    Preserves string literals and newlines so line structure and token boundaries stay intact.
    """
    if not code:
        return ""
    n = len(code)
    i = 0
    block_depth = 0
    in_line_comment = False
    in_string = False
    out: list[str] = []

    while i < n:
        ch = code[i]
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
            i += 1
            continue

        if block_depth > 0:
            if code.startswith("/-", i):
                block_depth += 1
                i += 2
                continue
            if code.startswith("-/", i):
                block_depth -= 1
                if block_depth == 0:
                    out.append(" ")
                i += 2
                continue
            if ch == "\n":
                out.append("\n")
            i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                out.append(code[i : i + 2])
                i += 2
                continue
            if ch == '"':
                in_string = False
            out.append(ch)
            i += 1
            continue

        if code.startswith("--", i):
            in_line_comment = True
            out.append(" ")
            i += 2
            continue
        if code.startswith("/-", i):
            block_depth = 1
            out.append(" ")
            i += 2
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def extract_fenced_blocks(text: str) -> list[tuple[str, str]]:
    """Parse Markdown fenced code blocks line-by-line, handling indented fences cleanly."""
    if not text:
        return []
    blocks: list[tuple[str, str]] = []
    in_block = False
    fence_ticks = ""
    lang = ""
    buf: list[str] = []

    for line in str(text).splitlines():
        stripped = line.strip()
        if not in_block:
            m = re.match(r"^(`{3,})([A-Za-z0-9_+-]*)\s*$", stripped)
            if m:
                in_block = True
                fence_ticks = m.group(1)
                lang = m.group(2).lower()
                buf = []
        else:
            if stripped == fence_ticks:
                dedented = textwrap.dedent("\n".join(buf)).strip()
                blocks.append((lang, dedented))
                in_block = False
                fence_ticks = ""
                lang = ""
                buf = []
            else:
                buf.append(line)
    return blocks


def _strip_think_sections(text: str, *, prompt_opened_think: bool = False) -> str:
    s = str(text)
    if prompt_opened_think and not s.lstrip().startswith("<think>"):
        s = "<think>\n" + s

    # Handle Qwen3 `enable_thinking=True` outputs where opening `<think>` was in the prompt
    # so `</think>` appears without any preceding `<think>`.
    while True:
        close_idx = s.find("</think>")
        if close_idx < 0:
            break
        open_idx = s.find("<think>")
        if open_idx < 0 or close_idx < open_idx:
            s = s[close_idx + len("</think>") :]
        else:
            break

    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL)
    if "<think>" in s:
        # Unclosed <think> (truncated mid-thought): do not extract drafts from inside thought
        s = re.sub(r"<think>.*$", "", s, flags=re.DOTALL)
    return s


def extract_last_lean_block(text: str, *, prompt_opened_think: bool = False) -> str:
    """Extract the final Lean 4 code block from a model response or raw Lean snippet.

    1. Strips ``<think>...</think>`` (including prompt-opened ``... </think>`` prefixes and any
       truncated unclosed ``<think>`` tail).
    2. Prefers the last ``lean4`` / ``lean`` fenced block containing a ``theorem`` declaration.
    3. Falls back to the last ``lean4`` / ``lean`` block, any fenced block with ``theorem``,
       any unlabeled fenced block, or raw Lean starting with Lean directives / ``import Mathlib`` / ``theorem ``.
    """
    if not text:
        return ""
    s = _strip_think_sections(str(text), prompt_opened_think=prompt_opened_think)
    blocks = extract_fenced_blocks(s)

    lean_blocks = [code for lang, code in blocks if lang in ("lean4", "lean") and code]
    for code in reversed(lean_blocks):
        if re.search(r"\btheorem\s+", strip_comments(code)):
            return code
    if lean_blocks:
        return lean_blocks[-1]

    for _, code in reversed(blocks):
        if code and re.search(r"\btheorem\s+", strip_comments(code)):
            return code

    unlabeled_blocks = [code for lang, code in blocks if lang == "" and code]
    if unlabeled_blocks:
        return unlabeled_blocks[-1]

    # Raw Lean fallback (no Lean markdown fences present)
    clean_s = strip_comments(s)
    first_nonempty = next((ln.strip() for ln in clean_s.splitlines() if ln.strip()), "")
    if first_nonempty.startswith(_RAW_LEAN_PREFIXES) and (
        re.search(r"\btheorem\s+", clean_s) or BANNED_RE.search(clean_s)
    ):
        return s.strip()

    idx = s.rfind("import Mathlib")
    if idx >= 0:
        return s[idx:].strip()

    thm_matches = list(re.finditer(r"(?:^|\n)[ \t]*theorem\s+", s))
    if thm_matches:
        start = thm_matches[-1].start()
        if s[start] == "\n":
            start += 1
        return s[start:].strip()

    idx = s.rfind("theorem ")
    if idx >= 0:
        return s[idx:].strip()
    return ""


def _find_decl_assign(clean_code: str, start_pos: int) -> int:
    """Locate the top-level ``:=`` separating a declaration's type from its body.

    Properly skips ``:=`` belonging to ``let`` / ``have`` bindings inside the proposition
    type as well as ``:=`` nested inside parentheses, brackets, or braces.
    """
    n = len(clean_code)
    i = start_pos
    depth = 0
    pending_lets = 0
    in_str = False
    openers = "([{⟨"
    closers = ")]}⟩"

    while i < n:
        ch = clean_code[i]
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

        # Stop if we hit a new unindented top-level declaration before finding `:=`
        if depth == 0 and ch == "\n":
            line_start = i + 1
            line_end = clean_code.find("\n", line_start)
            if line_end < 0:
                line_end = n
            raw_line = clean_code[line_start:line_end]
            if raw_line and not raw_line[0].isspace():
                stripped = raw_line.strip()
                if stripped and _TOP_LEVEL_CMD_RE.match(stripped):
                    return -1

        if ch in openers:
            depth += 1
            i += 1
            continue
        if ch in closers:
            depth = max(0, depth - 1)
            i += 1
            continue

        if depth == 0:
            if clean_code.startswith(":=", i):
                if pending_lets > 0:
                    pending_lets -= 1
                    i += 2
                    continue
                return i
            prev_ok = i == 0 or not (clean_code[i - 1].isalnum() or clean_code[i - 1] in "_'.")
            if prev_ok:
                for kw in ("let", "have"):
                    if clean_code.startswith(kw, i):
                        end_kw = i + len(kw)
                        if end_kw < n and not (clean_code[end_kw].isalnum() or clean_code[end_kw] in "_'."):
                            pending_lets += 1
                            i = end_kw - 1
                            break
        i += 1
    return -1


def _normalize_signature(raw_sig: str) -> str:
    """Normalize harmless whitespace variations without altering any mathematical tokens."""
    s = re.sub(r"\s+", " ", raw_sig).strip()
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    s = re.sub(r"\[\s+", "[", s)
    s = re.sub(r"\s+\]", "]", s)
    s = re.sub(r"\{\s+", "{", s)
    s = re.sub(r"\s+\}", "}", s)
    s = re.sub(r"⟨\s+", "⟨", s)
    s = re.sub(r"\s+⟩", "⟩", s)
    s = re.sub(r"\s+,", ",", s)
    # Normalize spacing around standalone `:` (excluding `:=`)
    s = re.sub(r"(?<!:)\s*:\s*(?!=)", " : ", s)
    return re.sub(r"\s+", " ", s).strip()


def extract_theorem_signature(code: str) -> tuple[str, str] | None:
    """Return ``(theorem_name, normalized_signature_up_to_assign)`` for the last theorem in ``code``."""
    if not code:
        return None
    clean = strip_comments(code)
    matches = list(re.finditer(r"\btheorem\s+([A-Za-z0-9_'.]+)\b", clean))
    if not matches:
        return None
    m = matches[-1]
    assign_pos = _find_decl_assign(clean, m.end())
    if assign_pos < 0:
        return None
    name = m.group(1).strip()
    sig = _normalize_signature(clean[m.end() : assign_pos])
    return name, sig


def extract_gt_header(ground_truth: str, gt_name: str) -> str:
    """Extract everything before ``theorem <gt_name>`` in ``ground_truth``, deduplicating directives."""
    if not ground_truth or not gt_name:
        return ""
    m = re.search(
        rf"^[ \t]*(?:@\[[^\]]+\]\s*)*(?:noncomputable\s+|private\s+|protected\s+)?theorem\s+{re.escape(gt_name)}\b",
        ground_truth,
        flags=re.MULTILINE,
    )
    if m is None:
        m = re.search(rf"\btheorem\s+{re.escape(gt_name)}\b", ground_truth)
    if m is None:
        return ""

    raw_header = ground_truth[: m.start()].strip()
    seen: set[str] = set()
    deduped: list[str] = []
    prev_blank = False
    for ln in raw_header.splitlines():
        key = re.sub(r"\s+", " ", ln.strip())
        if not key:
            if not prev_blank and deduped:
                deduped.append("")
                prev_blank = True
            continue
        if key.startswith(("import ", "set_option ", "open ")):
            if key in seen:
                continue
            seen.add(key)
        deduped.append(ln.strip() if key.startswith(("import ", "set_option ", "open ")) else ln)
        prev_blank = False
    return "\n".join(deduped).strip()


def _opened_plain_namespaces(lines: list[str]) -> set[str]:
    """Collect plain ``open Foo Bar`` namespaces already opened at top level."""
    opened: set[str] = set()
    for ln in lines:
        s = ln.strip()
        if s.startswith("open ") and not s.startswith("open scoped ") and "(" not in s and " in" not in s:
            for tok in s[len("open ") :].split():
                opened.add(tok)
    return opened


def ensure_header(candidate_code: str, gt_header: str) -> str:
    """Prepend missing ``ground_truth`` header directives (``import``/``set_option``/``open``) to ``candidate_code``."""
    if not gt_header:
        return candidate_code.strip()

    cand_lines = candidate_code.splitlines()
    cand_directives = {
        re.sub(r"\s+", " ", ln.strip())
        for ln in cand_lines
        if ln.strip().startswith(("import ", "set_option ", "open "))
    }
    cand_opened = _opened_plain_namespaces(cand_lines)

    missing_imports: list[str] = []
    missing_directives: list[str] = []
    extra_defs: list[str] = []

    for ln in gt_header.splitlines():
        s = ln.strip()
        norm_s = re.sub(r"\s+", " ", s)
        if not norm_s:
            continue
        if norm_s.startswith("import "):
            if norm_s not in cand_directives:
                missing_imports.append(norm_s)
        elif norm_s.startswith("set_option "):
            if norm_s not in cand_directives:
                missing_directives.append(norm_s)
        elif norm_s.startswith("open "):
            if norm_s in cand_directives:
                continue
            if not norm_s.startswith("open scoped ") and "(" not in norm_s and " in" not in norm_s:
                req_ns = set(norm_s[len("open ") :].split())
                if req_ns and req_ns.issubset(cand_opened):
                    continue
            missing_directives.append(norm_s)
        else:
            if s not in candidate_code:
                extra_defs.append(ln)

    if not missing_imports and not missing_directives and not extra_defs:
        return candidate_code.strip()

    # Keep all `import` lines strictly at the top of the Lean file in ground_truth order
    gt_imports = [ln.strip() for ln in gt_header.splitlines() if ln.strip().startswith("import ")]
    cand_imports = [ln.strip() for ln in cand_lines if ln.strip().startswith("import ")]
    cand_rest = [ln for ln in cand_lines if not ln.strip().startswith("import ")]

    seen_imp: set[str] = set()
    all_imports: list[str] = []
    for imp in gt_imports + cand_imports:
        key = re.sub(r"\s+", " ", imp.strip())
        if key not in seen_imp:
            seen_imp.add(key)
            all_imports.append(key)

    parts: list[str] = []
    if all_imports:
        parts.append("\n".join(all_imports))
    if missing_directives:
        parts.append("\n".join(missing_directives))
    if extra_defs:
        parts.append("\n".join(extra_defs))
    rest_body = "\n".join(cand_rest).strip()
    if rest_body:
        parts.append(rest_body)
    return "\n\n".join(parts).strip()


def _has_illegal_scope_at_target(clean_prefix: str, gt_clean_header: str) -> bool:
    """Detect sneaky unclosed ``namespace`` or ``variable`` directives mutating the target theorem."""
    frames: list[tuple[str, bool]] = []  # (kind, had_variable)
    root_has_var = False
    gt_has_var = bool(re.search(r"^[ \t]*variable\b", gt_clean_header, flags=re.MULTILINE))
    gt_has_ns = bool(re.search(r"^[ \t]*namespace\b", gt_clean_header, flags=re.MULTILINE))

    for ln in clean_prefix.splitlines():
        if not ln or ln[0].isspace():
            continue
        s = ln.strip()
        if s.startswith("namespace "):
            for seg in s[len("namespace ") :].split()[0].split("."):
                if seg:
                    frames.append(("namespace", False))
        elif s == "section" or s.startswith("section "):
            frames.append(("section", False))
        elif s == "end" or s.startswith("end "):
            target = s[len("end") :].strip()
            count = len(target.split(".")) if target else 1
            for _ in range(count):
                if frames:
                    frames.pop()
        elif s.startswith(("variable ", "variable(", "variable{", "variable[")):
            if frames:
                kind, _ = frames[-1]
                frames[-1] = (kind, True)
            else:
                root_has_var = True

    if not gt_has_ns and any(k == "namespace" for k, _ in frames):
        return True
    if not gt_has_var and (root_has_var or any(has_v for _, has_v in frames)):
        return True
    return False


def bind_and_validate_proof(
    solution_text: str,
    ground_truth: str,
    *,
    prompt_opened_think: bool = False,
) -> tuple[str | None, str]:
    """Extract, anti-cheat scan, signature-validate, and header-bind a candidate Lean 4 proof.

    Accepts either a full LLM response (with ``<think>`` / prose / Markdown fences) or raw Lean code.

    Returns:
        ``(bound_code, reason)`` where ``reason`` is one of:
        ``"ok"``, ``"no_code_block"``, ``"banned_token"``, or ``"sig_mismatch"``.
    """
    code = extract_last_lean_block(solution_text, prompt_opened_think=prompt_opened_think)
    if not code or not code.strip():
        return None, "no_code_block"

    clean_code = strip_comments(code)
    if BANNED_RE.search(clean_code):
        return None, "banned_token"

    gt_sig = extract_theorem_signature(ground_truth)
    if gt_sig is None:
        return None, "sig_mismatch"
    gt_name, gt_norm_sig = gt_sig
    gt_header = extract_gt_header(ground_truth, gt_name)
    gt_clean_header = strip_comments(gt_header)

    # Check if the exact target theorem name appears in candidate code
    named_matches = list(re.finditer(rf"\btheorem\s+({re.escape(gt_name)})\b", clean_code))
    bound_candidate = code

    if named_matches:
        if len(named_matches) > 1:
            return None, "sig_mismatch"
        m = named_matches[0]
        if _has_illegal_scope_at_target(clean_code[: m.start()], gt_clean_header):
            return None, "sig_mismatch"
        assign_pos = _find_decl_assign(clean_code, m.end())
        if assign_pos < 0:
            return None, "sig_mismatch"
        proof_tail = clean_code[assign_pos + 2 :].strip()
        if not proof_tail:
            return None, "sig_mismatch"
        cand_norm_sig = _normalize_signature(clean_code[m.end() : assign_pos])
        if cand_norm_sig != gt_norm_sig:
            return None, "sig_mismatch"
    else:
        # Allow renamed theorem ONLY if the full normalized signature is 100% identical (zero weakening)
        all_matches = list(re.finditer(r"\btheorem\s+([A-Za-z0-9_'.]+)\b", clean_code))
        if not all_matches:
            return None, "sig_mismatch"
        m = all_matches[-1]
        c_name = m.group(1).strip()
        if _has_illegal_scope_at_target(clean_code[: m.start()], gt_clean_header):
            return None, "sig_mismatch"
        assign_pos = _find_decl_assign(clean_code, m.end())
        if assign_pos < 0:
            return None, "sig_mismatch"
        proof_tail = clean_code[assign_pos + 2 :].strip()
        if not proof_tail:
            return None, "sig_mismatch"
        cand_norm_sig = _normalize_signature(clean_code[m.end() : assign_pos])
        if cand_norm_sig != gt_norm_sig:
            return None, "sig_mismatch"
        # Safely rename the last theorem identifier in candidate code to `gt_name`
        raw_matches = list(re.finditer(rf"\btheorem\s+{re.escape(c_name)}\b", bound_candidate))
        if not raw_matches:
            return None, "sig_mismatch"
        rm = raw_matches[-1]
        bound_candidate = (
            bound_candidate[: rm.start()]
            + f"theorem {gt_name}"
            + bound_candidate[rm.end() :]
        )

    bound_code = ensure_header(bound_candidate, gt_header)
    if BANNED_RE.search(strip_comments(bound_code)):
        return None, "banned_token"
    return bound_code, "ok"


def _find_final_lean_fence_start_line(lines: list[str]) -> int:
    """Return the 0-based opening line index of the final Lean fenced code block, or -1 if none."""
    spans: list[tuple[int, str, str]] = []
    in_block = False
    fence_ticks = ""
    lang = ""
    start_idx = -1
    buf: list[str] = []

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not in_block:
            m = re.match(r"^(`{3,})([A-Za-z0-9_+-]*)\s*$", stripped)
            if m:
                in_block = True
                fence_ticks = m.group(1)
                lang = m.group(2).lower()
                start_idx = idx
                buf = []
        else:
            if stripped == fence_ticks:
                code = textwrap.dedent("\n".join(buf)).strip()
                spans.append((start_idx, lang, code))
                in_block = False
                fence_ticks = ""
                lang = ""
                buf = []
            else:
                buf.append(line)

    for start_line, b_lang, code in reversed(spans):
        if b_lang in ("lean4", "lean") and code:
            return start_line
    for start_line, _, code in reversed(spans):
        if code and re.search(r"\btheorem\s+", strip_comments(code)):
            return start_line
    for start_line, b_lang, code in reversed(spans):
        if b_lang == "" and code:
            return start_line
    return -1


def _strip_fenced_blocks_from_prose(text: str) -> str:
    """Remove any fenced code blocks from prose text so earlier code snippets do not count as prose."""
    out_lines: list[str] = []
    in_block = False
    fence_ticks = ""
    for line in text.splitlines():
        stripped = line.strip()
        if not in_block:
            m = re.match(r"^(`{3,})([A-Za-z0-9_+-]*)\s*$", stripped)
            if m:
                in_block = True
                fence_ticks = m.group(1)
                continue
            out_lines.append(line)
        else:
            if stripped == fence_ticks:
                in_block = False
                fence_ticks = ""
    return "\n".join(out_lines)


def has_reasoning_trace(text: str, min_chars: int = 40) -> bool:
    """Return ``True`` iff ``text`` has a ``<think>...</think>`` trace or pre-code Proof Plan prose.

    Specifically checks:
      1. ``<think>...</think>`` with ``>= min_chars`` stripped body, OR
      2. ``>= min_chars`` of non-code reasoning prose (e.g. ``### Proof Plan``) appearing
         before the final Lean fenced code block.
    """
    if not text or not isinstance(text, str):
        return False

    think_bodies = re.findall(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    if think_bodies:
        combined_think = "\n".join(body.strip() for body in think_bodies if body.strip()).strip()
        if len(combined_think) >= min_chars:
            return True

    clean_no_think = _strip_think_sections(text)
    lines = clean_no_think.splitlines()
    fence_start = _find_final_lean_fence_start_line(lines)
    if fence_start <= 0:
        return False

    pre_fence_text = "\n".join(lines[:fence_start])
    prose_only = _strip_fenced_blocks_from_prose(pre_fence_text).strip()
    return len(prose_only) >= min_chars
