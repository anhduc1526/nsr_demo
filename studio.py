"""Validated bridge from the animation controls to inference engines."""
from dataclasses import asdict
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import time
from core import Evidence, ROOT, Schema, parse_schemas, validate_request
from engines import TeachingEngine


def _has_model_runtime() -> bool:
    return all(importlib.util.find_spec(pkg) is not None for pkg in ("torch", "transformers"))


def _sorted_checkpoints(folder: Path, recursive: bool = False) -> list[Path]:
    if not folder.is_dir():
        return []
    files = folder.rglob("*.pt") if recursive else folder.glob("*.pt")
    return sorted(
        (p for p in files if p.is_file()),
        key=lambda p: (p.name not in ("seed_0.pt", "best.pt"), p.name != "seed_0.pt", str(p)),
    )


def discover_checkpoints() -> list[str]:
    candidates: list[Path] = []
    env_ckpt = os.getenv("GNSR_CHECKPOINT", "").strip()
    if env_ckpt:
        candidates.append(Path(env_ckpt).expanduser())
    candidates.extend(_sorted_checkpoints(ROOT / "checkpoints", recursive=True))
    candidates.extend(_sorted_checkpoints(ROOT.parent / "nsr_server", recursive=False))
    candidates.extend(_sorted_checkpoints(ROOT.parent / "nsr_logs_server", recursive=False))
    candidates.extend(_sorted_checkpoints(ROOT.parent / "nsr" / "checkpoints", recursive=True))
    candidates.extend(_sorted_checkpoints(ROOT.parent / "CS221_GNSR" / "checkpoints", recursive=True))

    seen: set[str] = set()
    resolved: list[str] = []
    for candidate in candidates:
        try:
            path = candidate.resolve()
        except OSError:
            continue
        key = str(path)
        if path.is_file() and key not in seen:
            seen.add(key)
            resolved.append(key)
    return resolved


def initial_config(case, schema_map, default_backend=None):
    discovered = discover_checkpoints()
    env_backend = os.getenv("GNSR_DEFAULT_BACKEND", "").strip().lower()
    if default_backend in ("teaching", "checkpoint"):
        backend = default_backend
    elif env_backend in ("teaching", "checkpoint"):
        backend = env_backend
    elif discovered and _has_model_runtime():
        backend = "checkpoint"
    else:
        backend = "teaching"
    golds = case.get("golds") or []
    return {
        "backend": backend,
        "checkpoint": discovered[0] if discovered else "",
        "device": "cpu",
        "use_type_constraints": True,
        "cards": [
            {
                "id": f"E{i+1}",
                "marked": text,
                "active": True,
                "gold": golds[i] if i < len(golds) else None,
            }
            for i, text in enumerate(case["evidence"])
        ],
        "schemas": [asdict(schema_map[name]) for name in case["relations"]],
        "case_name": case["name"],
    }


def run_studio(config, checkpoint_loader=None):
    if not isinstance(config, dict) or len(json.dumps(config)) > 1_000_000:
        raise ValueError("Cấu hình không hợp lệ hoặc quá lớn.")
    cards = config.get("cards")
    if not isinstance(cards, list) or not 1 <= len(cards) <= 8:
        raise ValueError("Hồ sơ cần từ 1 đến 8 câu.")
    if any(
        not isinstance(c, dict)
        or not isinstance(c.get("id"), str)
        or not isinstance(c.get("marked"), str)
        or not isinstance(c.get("active"), bool)
        or not (c.get("gold") is None or (isinstance(c.get("gold"), str) and len(c.get("gold")) <= 200))
        for c in cards
    ):
        raise ValueError("Dữ liệu câu không hợp lệ.")
    if len({c["id"] for c in cards}) != len(cards):
        raise ValueError("Mã câu bị trùng.")
    use_tc = config.get("use_type_constraints", True)
    if not isinstance(use_tc, bool):
        raise ValueError("use_type_constraints phải là giá trị boolean.")
    active_cards = [c for c in cards if c["active"]]
    evidence = [Evidence.parse(c["id"], c["marked"]) for c in active_cards]
    schemas = list(parse_schemas(config.get("schemas")).values())
    validate_request(evidence, schemas)
    effective_schemas = (
        schemas
        if use_tc
        else [Schema.parse(asdict(s.without_type_constraints())) for s in schemas]
    )
    if config.get("backend") == "teaching":
        engine = TeachingEngine()
    elif config.get("backend") == "checkpoint":
        checkpoint = config.get("checkpoint", "")
        if not isinstance(checkpoint, str) or not checkpoint.strip():
            raise ValueError("Nhập đường dẫn checkpoint (seed_0.pt hoặc best.pt) trong Thiết lập.")
        path = Path(checkpoint).expanduser().resolve()
        if not path.is_file():
            raise ValueError("Không tìm thấy file checkpoint (seed_0.pt / best.pt).")
        device = config.get("device", "cpu")
        if device not in ("cpu", "cuda"):
            raise ValueError("Thiết bị phải là cpu hoặc cuda.")
        if checkpoint_loader is None:
            from engines import CheckpointEngine
            engine = CheckpointEngine(str(path), device)
        else:
            engine = checkpoint_loader(str(path), device, path.stat().st_mtime_ns)
    else:
        raise ValueError("Backend không được hỗ trợ.")
    start = time.perf_counter()
    if hasattr(engine, "run_pair"):
        traces = engine.run_pair(evidence, effective_schemas, ("global", "within_sentence"))
        global_trace, baseline_trace = traces["global"], traces["within_sentence"]
    else:
        global_trace = engine.run(evidence, effective_schemas, "global")
        baseline_trace = engine.run(evidence, effective_schemas, "within_sentence")
    golds = [c.get("gold") or None for c in active_cards]
    for tr in (global_trace, baseline_trace):
        meta = tr.setdefault("metadata", {})
        meta["use_type_constraints"] = use_tc
        meta["golds"] = golds
    return {
        "global": global_trace,
        "baseline": baseline_trace,
        "seconds": round(time.perf_counter() - start, 3),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
