"""Data loaders for Open-World Bench paper figures.

All loaders read OWB's native, replay-verified JSON artifacts directly:
  - ``assets/evaluation/memory-probes/calibration-v1/calibration.json``
  - ``probe_runner`` episode folders (``config.json`` + ``summary.json`` + ``verification.json``)
  - ``checkpoint_report.json`` or raw checkpoint-start episode directories (incl. ``search.json``)
  - Accumulation-degradation sweep JSON (schema in ``scripts/schemas/accumulation_example.json``)
  - Tier-1 summary JSON (schema in ``scripts/schemas/tier1_summary_example.json``)
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np

DEFAULT_OWB_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PAPER_FIGS_DIR = DEFAULT_OWB_ROOT.parent / "-icml2027-Long-horizon-Embodied-Benchmark" / "figs"

# Default knobs for Tier-2 probes (matches owb/bench/probes.py & memory-v1.json)
DEFAULT_PROBE_KNOBS = {
    "working": {"load": 4, "transform": "hold", "gap": 1},
    "episodic": {"events": 4, "delay": 8, "query": "what", "lure": 0},
    "spatial": {"route": 3, "delay": 0, "decoys": 1},
    "semantic": {"roles": 3, "exposures": 2, "delay": 8, "conflict": 0, "queries": 2},
    "procedural": {"steps": 3, "branch": 0, "delay": 8, "practice": 0, "interference": 0},
}


def resolve_owb_root(owb_root: str | Path | None = None) -> Path:
    if owb_root is not None:
        return Path(owb_root).expanduser().resolve()
    return DEFAULT_OWB_ROOT.resolve()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_calibration_json(owb_root: Path | None = None, path: Path | None = None) -> dict:
    """Load Tier-2 ``calibration.json`` (420 guided episodes, 2,100 scripted tests)."""
    if path is None:
        root = resolve_owb_root(owb_root)
        path = root / "assets" / "evaluation" / "memory-probes" / "calibration-v1" / "calibration.json"
    return json.loads(Path(path).read_text())


def extract_calibration_defaults(cal_data: dict) -> dict[str, dict[str, dict]]:
    """Return ``{agent: {family: {mean, se, chance, valid, delay}}}`` at default knob levels."""
    # Map each family to one representative default (knob, level) present in calibration.json
    default_selector = {
        "working": ("load", 4),
        "episodic": ("delay", 8),
        "spatial": ("route", 3),
        "semantic": ("exposures", 2),
        "procedural": ("steps", 3),
    }
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in cal_data.get("aggregates", []):
        fam = row["family"]
        if fam in default_selector and (row["knob"], row["level"]) == default_selector[fam]:
            out[row["agent"]][fam] = {
                "mean": float(row["mean"]),
                "se": float(row.get("se", 0.0)),
                "chance": float(row.get("chance", 0.0)) if row.get("chance") is not None else 0.0,
                "valid": row.get("valid"),
                "delay": row.get("delay_keyframes"),
            }
    return dict(out)


def extract_calibration_sweep(cal_data: dict, family: str, knob: str) -> dict[str, list[dict]]:
    """Return ``{agent: [sorted rows by numeric level]}`` for a (family, knob) sweep."""
    by_agent: dict[str, list[dict]] = defaultdict(list)
    for row in cal_data.get("aggregates", []):
        if row["family"] == family and row["knob"] == knob:
            by_agent[row["agent"]].append(row)
    for agent in by_agent:
        by_agent[agent].sort(key=lambda r: float(r["level"]) if isinstance(r["level"], (int, float)) else str(r["level"]))
    return dict(by_agent)


def load_verified_probe_runs(roots: list[str | Path], *, require_verified: bool = True) -> list[dict]:
    """Scan ``probe_runner`` directories and aggregate verified Tier-2 probe groups.

    Mirrors ``owb.bench.probe_memory.summarize_probe_runs`` without requiring ``owb`` to be installed.
    """
    groups = defaultdict(list)
    seen = set()
    for root in roots:
        root_p = Path(root).expanduser()
        for cfg_path in sorted(root_p.rglob("config.json")):
            folder = cfg_path.parent.resolve()
            if folder in seen:
                continue
            seen.add(folder)
            try:
                config = json.loads(cfg_path.read_text())
                if config.get("tier") != 2:
                    continue
                summary = json.loads((folder / "summary.json").read_text())
                if require_verified:
                    ver = json.loads((folder / "verification.json").read_text())
                    if not ver.get("replay_verified"):
                        continue
                    if (folder / "actions.jsonl").is_file() and summary.get("actions_sha256"):
                        if _sha256(folder / "actions.jsonl") != summary["actions_sha256"]:
                            continue
            except (OSError, ValueError, KeyError):
                continue
            key_dict = {
                "family": config["family"],
                "knobs": config.get("knobs", {}),
                "control": bool(config.get("control", False)),
                "model": config.get("model", "unknown"),
                "memory_method": config.get("memory_method") or "none",
                "carry_memory": bool(config.get("carry_memory", False)),
            }
            groups[json.dumps(key_dict, sort_keys=True)].append((config, summary))

    rows = []
    for key, items in sorted(groups.items()):
        meta = json.loads(key)
        scores = [float(s["score"]) for _, s in items if s.get("score") is not None]
        valid_scores = [
            float(s["score"])
            for _, s in items
            if s.get("score") is not None
            and (s.get("probe", {}).get("validity") or {}).get("valid") is not False
        ]
        valid_flags = [
            bool((s.get("probe", {}).get("validity") or {}).get("valid"))
            for _, s in items
            if (s.get("probe", {}).get("validity") or {}).get("valid") is not None
        ]
        arr = np.asarray(valid_scores if valid_scores else scores, dtype=float)
        mean = float(np.mean(arr)) if len(arr) else None
        se = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
        rows.append({
            **meta,
            "n": len(items),
            "mean": mean,
            "se": se,
            "valid_fraction": float(np.mean(valid_flags)) if valid_flags else 1.0,
        })
    return rows


def load_ladder_data(report_json: Path | None = None, run_dirs: list[Path] | None = None) -> dict:
    """Load Memory Ladder metrics from ``checkpoint-report.json`` or raw episode folders.

    Returns a normalized dict:
      {
        "title_subtitle": str,
        "splits": {
           "all": {rung: {"next_rate": float, "reach_rate": float, "n": int}},
           "known": ...,
           "unseen": ...,
        }
      }
    """
    episodes = []
    if report_json is not None:
        raw = json.loads(Path(report_json).read_text())
        episodes = [r for r in raw.get("rows", []) if r.get("scored", True)]
    elif run_dirs:
        seen = set()
        for root in run_dirs:
            for cfg_path in sorted(Path(root).rglob("config.json")):
                folder = cfg_path.parent.resolve()
                if folder in seen:
                    continue
                seen.add(folder)
                if not (folder / "summary.json").is_file():
                    continue
                cfg = json.loads(cfg_path.read_text())
                summ = json.loads((folder / "summary.json").read_text())
                ver_p = folder / "verification.json"
                if ver_p.is_file():
                    ver = json.loads(ver_p.read_text())
                    if not ver.get("replay_verified"):
                        continue
                start = cfg.get("start_milestone", 0)
                gained = summ.get("milestones_gained", summ.get("milestones_completed", 0) - start)
                search_p = folder / "search.json"
                first = None
                if search_p.is_file():
                    segs = json.loads(search_p.read_text()).get("segments") or []
                    first = segs[0] if segs else None
                episodes.append({
                    "condition": cfg.get("information_condition", "observation_only"),
                    "next": bool(gained >= 1),
                    "first_kind": first["kind"] if first else None,
                    "first_reached": (first["reached_step"] is not None) if first else None,
                    "world": cfg.get("world", ""),
                    "task": cfg.get("task", ""),
                })

    def _agg(subset):
        by_rung = defaultdict(list)
        for ep in subset:
            by_rung[ep["condition"]].append(ep)
        res = {}
        for cond, rs in by_rung.items():
            reaches = [bool(r["first_reached"]) for r in rs if r.get("first_reached") is not None]
            res[cond] = {
                "next_rate": float(np.mean([bool(r["next"]) for r in rs])),
                "reach_rate": float(np.mean(reaches)) if reaches else None,
                "n": len(rs),
            }
        return res

    known = [e for e in episodes if e.get("first_kind") in ("known", "seen_by_earlier_operator")]
    unseen = [e for e in episodes if e.get("first_kind") == "unseen"]
    return {
        "subtitle": f"Verified checkpoint starts (n = {len(episodes)} episodes)",
        "splits": {
            "all": _agg(episodes),
            "known": _agg(known),
            "unseen": _agg(unseen),
        },
    }


def load_accumulation_json(path: Path) -> dict:
    """Load fixed-delay memory-accumulation sweep JSON (see schemas/accumulation_example.json)."""
    return json.loads(Path(path).read_text())


def load_tier1_summary_json(path: Path) -> dict:
    """Load Tier-1 progress + compute summary JSON (see schemas/tier1_summary_example.json)."""
    return json.loads(Path(path).read_text())
