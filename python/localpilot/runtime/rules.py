"""Project-specific rule loader (`.localpilot/rules.json`) for Agy LocalPilot.

Allows games like Yudian to keep custom jargon blacklists, regex rules,
player-facing panel identifiers, input-smoke hotkeys, and release-smoke invariants
inside the game repository rather than hardcoding them into the generic plugin.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence


def _as_str_list(val: Any) -> list[str]:
    if not isinstance(val, (list, tuple)):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in val:
        s = str(item or "").strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _as_regex_list(val: Any) -> list[dict[str, str]]:
    if not isinstance(val, (list, tuple)):
        return []
    out: list[dict[str, str]] = []
    for idx, item in enumerate(val):
        if not isinstance(item, dict):
            continue
        pat = str(item.get("pattern") or "").strip()
        if not pat:
            continue
        rid = str(item.get("id") or f"rule_{idx + 1}").strip()
        sev = str(item.get("severity") or "warning").strip().lower()
        if sev not in ("blocker", "warning", "notice"):
            sev = "warning"
        summary = str(item.get("summary") or f"Matched custom project regex '{pat}'").strip()
        out.append({"id": rid, "pattern": pat, "severity": sev, "summary": summary})
    return out


def _candidate_rule_files(
    *,
    rules_path: Path | str | None = None,
    project_dir: Path | str | None = None,
    search_dirs: Sequence[Path | str] = (),
) -> list[Path]:
    cands: list[Path] = []
    if rules_path:
        p = Path(rules_path).expanduser()
        if p.is_dir():
            cands.append(p / ".localpilot" / "rules.json")
            cands.append(p / "rules.json")
        else:
            cands.append(p)
        return cands

    roots: list[Path] = []
    if project_dir:
        pd = Path(project_dir).expanduser().resolve()
        roots.extend([pd, pd.parent, pd.parent.parent])
    for raw in search_dirs:
        if raw:
            sd = Path(raw).expanduser().resolve()
            roots.extend([sd, sd.parent, sd.parent.parent])
    cwd = Path.cwd().resolve()
    roots.extend([cwd, cwd.parent, cwd.parent.parent])

    seen: set[Path] = set()
    for r in roots:
        if r in seen:
            continue
        seen.add(r)
        cands.append(r / ".localpilot" / "rules.json")
    return cands


def load_project_rules(
    rules_path: Path | str | None = None,
    *,
    project_dir: Path | str | None = None,
    search_dirs: Sequence[Path | str] = (),
) -> dict[str, Any]:
    """Load optional `.localpilot/rules.json`, returning normalized defaults if absent."""
    empty: dict[str, Any] = {
        "rulesPath": "",
        "projectName": "",
        "bannedTokens": [],
        "bannedRegexes": [],
        "playerPanels": [],
        "allowedProceduralNames": [],
        "inputSmoke": {},
        "releaseSmoke": {},
        "restartCheck": {},
        "referenceFrames": [],
    }
    chosen: Path | None = None
    for cand in _candidate_rule_files(
        rules_path=rules_path,
        project_dir=project_dir,
        search_dirs=search_dirs,
    ):
        if cand.is_file():
            chosen = cand.resolve()
            break

    if chosen is None:
        return empty

    try:
        raw = json.loads(chosen.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        if rules_path is not None:
            raise ValueError(f"Failed to parse rules file {chosen}: {exc}") from exc
        return empty

    if not isinstance(raw, dict):
        if rules_path is not None:
            raise ValueError(f"Rules file {chosen} must contain a JSON object")
        return empty

    base_dir = chosen.parent.parent
    refs: list[str] = []
    for rf in _as_str_list(raw.get("referenceFrames")):
        rp = Path(rf).expanduser()
        if not rp.is_absolute():
            rp = (base_dir / rp).resolve()
        refs.append(str(rp))

    return {
        "rulesPath": str(chosen),
        "projectName": str(raw.get("projectName") or "").strip(),
        "bannedTokens": _as_str_list(raw.get("bannedTokens")),
        "bannedRegexes": _as_regex_list(raw.get("bannedRegexes")),
        "playerPanels": _as_str_list(raw.get("playerPanels")),
        "allowedProceduralNames": _as_str_list(raw.get("allowedProceduralNames")),
        "inputSmoke": dict(raw.get("inputSmoke")) if isinstance(raw.get("inputSmoke"), dict) else {},
        "releaseSmoke": dict(raw.get("releaseSmoke")) if isinstance(raw.get("releaseSmoke"), dict) else {},
        "restartCheck": dict(raw.get("restartCheck")) if isinstance(raw.get("restartCheck"), dict) else {},
        "referenceFrames": refs,
    }


def resolve_rules_for_play(
    *,
    rules_path: str | None = None,
    project_path: str | None = None,
    bridge_json_path: str | None = None,
    out_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Auto-discover `.localpilot/rules.json` from CLI arguments and working directory."""
    search_dirs: list[Path] = []
    if bridge_json_path:
        bj = Path(bridge_json_path).expanduser().resolve()
        search_dirs.append(bj.parent)
    if out_dir:
        search_dirs.append(Path(out_dir).expanduser().resolve())
    return load_project_rules(rules_path, project_dir=project_path, search_dirs=search_dirs)
