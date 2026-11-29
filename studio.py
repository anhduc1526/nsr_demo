"""Validated bridge from the animation controls to inference engines."""
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from core import Evidence, parse_schemas, validate_request
from engines import TeachingEngine

def initial_config(case, schema_map):
    return {"backend":"teaching", "checkpoint":os.getenv("GNSR_CHECKPOINT", ""), "device":"cpu",
            "cards":[{"id":f"E{i+1}","marked":text,"active":True} for i,text in enumerate(case["evidence"])],
            "schemas":[asdict(schema_map[name]) for name in case["relations"]], "case_name":case["name"]}

def run_studio(config, checkpoint_loader=None):
    if not isinstance(config,dict) or len(json.dumps(config)) > 1_000_000:
        raise ValueError("Cấu hình không hợp lệ hoặc quá lớn.")
    cards=config.get("cards")
    if not isinstance(cards,list) or not 1 <= len(cards) <= 8:
        raise ValueError("Hồ sơ cần từ 1 đến 8 câu.")
    if any(not isinstance(c,dict) or not isinstance(c.get("id"),str) or not isinstance(c.get("marked"),str) or not isinstance(c.get("active"),bool) for c in cards):
        raise ValueError("Dữ liệu câu không hợp lệ.")
    if len({c["id"] for c in cards}) != len(cards):
        raise ValueError("Mã câu bị trùng.")
    evidence=[Evidence.parse(c["id"],c["marked"]) for c in cards if c["active"]]
    schemas=list(parse_schemas(config.get("schemas")).values())
    validate_request(evidence,schemas)
    if config.get("backend") == "teaching":
        engine=TeachingEngine()
    elif config.get("backend") == "checkpoint":
        checkpoint=config.get("checkpoint", "")
        if not isinstance(checkpoint,str) or not checkpoint.strip():
            raise ValueError("Nhập đường dẫn best.pt trong Thiết lập.")
        path=Path(checkpoint).expanduser().resolve()
        if not path.is_file():
            raise ValueError("Không tìm thấy checkpoint best.pt.")
        device=config.get("device","cpu")
        if device not in ("cpu","cuda"):
            raise ValueError("Thiết bị phải là cpu hoặc cuda.")
        if checkpoint_loader is None:
            from engines import CheckpointEngine
            engine=CheckpointEngine(str(path),device)
        else:
            engine=checkpoint_loader(str(path),device,path.stat().st_mtime_ns)
    else:
        raise ValueError("Backend không được hỗ trợ.")
    start=time.perf_counter()
    return {"global":engine.run(evidence,schemas,"global"), "baseline":engine.run(evidence,schemas,"within_sentence"),
            "seconds":round(time.perf_counter()-start,3), "timestamp":datetime.now(timezone.utc).isoformat()}
