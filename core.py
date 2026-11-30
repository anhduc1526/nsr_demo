"""Input validation and serializable inference traces, independent of Streamlit."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parent
MOUTH = "mouth of the watercourse"
WATER = "located in or next to body of water"
MODES = {"global": "Toàn bộ hồ sơ", "within_sentence": "Ngắt liên kết giữa các câu", "local": "Bỏ qua reasoner"}
MARKERS = ("[H]", "[/H]", "[T]", "[/T]")


@dataclass(frozen=True)
class Evidence:
    id: str
    marked: str
    head: str
    tail: str
    sentence: str

    @classmethod
    def parse(cls, identifier: str, marked: str) -> "Evidence":
        marked = marked.strip()
        if not marked or len(marked) > 4000:
            raise ValueError("Mỗi câu cần có từ 1 đến 4.000 ký tự.")
        for marker in MARKERS:
            if marked.count(marker) != 1:
                raise ValueError("Mỗi câu phải có đúng một cặp [H]...[/H] và [T]...[/T].")
        matches = list(re.finditer(r"\[([HT])\](.*?)\[/\1\]", marked, re.S))
        if len(matches) != 2 or {m[1] for m in matches} != {"H", "T"}:
            raise ValueError("Marker head/tail phải đóng đúng thứ tự và không được lồng nhau.")
        entities = {m[1]: m[2].strip() for m in matches}
        if any(not v or "[" in v or "]" in v for v in entities.values()):
            raise ValueError("Thực thể không được để trống hoặc chứa marker lồng nhau.")
        if any(m in marked for m in ("[HEAD]", "[/HEAD]", "[TAIL]", "[/TAIL]", "[SEP]", "[CLS]", "[PAD]", "[MASK]", "[UNK]")):
            raise ValueError("Câu chứa token dành riêng cho encoder; hãy bỏ các token đó.")
        sentence = re.sub(r"\[/?[HT]\]", "", marked)
        return cls(str(identifier), marked, entities["H"], entities["T"], sentence)

    def model_sentence(self) -> str:
        text = self.marked
        for source, target in (("[H]", "[HEAD]"), ("[/H]", "[/HEAD]"), ("[T]", "[TAIL]"), ("[/T]", "[/TAIL]")):
            text = text.replace(source, f" {target} ")
        return " ".join(text.split())


def strip_type_constraints(template: str) -> str:
    """Remove parenthesized entity type constraints from a relation template."""
    cleaned = re.sub(r"\s*\([^)]*\)", "", template)
    return re.sub(r"\s+", " ", cleaned).strip()


@dataclass(frozen=True)
class Schema:
    relation: str
    positive_template: str
    negative_template: str

    def without_type_constraints(self) -> "Schema":
        return Schema(
            relation=self.relation,
            positive_template=strip_type_constraints(self.positive_template),
            negative_template=strip_type_constraints(self.negative_template),
        )

    @classmethod
    def parse(cls, row: dict) -> "Schema":
        if not isinstance(row, dict):
            raise ValueError("Mỗi schema phải là một object JSON.")
        values = [row.get(k) for k in ("relation", "positive_template", "negative_template")]
        if any(not isinstance(v, str) or not v.strip() or len(v) > 3000 for v in values):
            raise ValueError("Schema cần relation, positive_template và negative_template dạng chuỗi, không rỗng.")
        for template in values[1:]:
            if template.count("[HEAD]") != 1 or template.count("[TAIL]") != 1:
                raise ValueError("Mỗi template cần đúng một [HEAD] và một [TAIL].")
            rest = template.replace("[HEAD]", "").replace("[TAIL]", "")
            if "[" in rest or "]" in rest:
                raise ValueError("Template chứa marker không được hỗ trợ.")
        return cls(*(v.strip() for v in values))


def load_schemas(path: Path | None = None) -> dict[str, Schema]:
    rows = json.loads((path or ROOT / "data" / "relation_schemas.json").read_text(encoding="utf-8"))
    return parse_schemas(rows)


def parse_schemas(rows: list) -> dict[str, Schema]:
    if not isinstance(rows, list) or not rows or len(rows) > 200:
        raise ValueError("Schema JSON phải là danh sách từ 1 đến 200 quan hệ.")
    parsed = [Schema.parse(row) for row in rows]
    if len({s.relation for s in parsed}) != len(parsed):
        raise ValueError("Tên quan hệ trong schema không được trùng nhau.")
    return {s.relation: s for s in parsed}


def validate_request(evidence: list[Evidence], schemas: list[Schema]) -> None:
    if not 1 <= len(evidence) <= 8:
        raise ValueError("Chọn từ 1 đến 8 câu cho một hồ sơ.")
    if not 2 <= len(schemas) <= 15:
        raise ValueError("Chọn từ 2 đến 15 quan hệ ứng viên.")
    if len({e.id for e in evidence}) != len(evidence):
        raise ValueError("Mã các câu phải khác nhau.")
    if len({s.relation for s in schemas}) != len(schemas):
        raise ValueError("Quan hệ ứng viên bị trùng.")


def propositions(evidence: list[Evidence], schemas: list[Schema]) -> list[dict]:
    result = []
    # This order is exactly the EvalCollator order: all positive, then all negative.
    for positive in (True, False):
        for item in evidence:
            for schema in schemas:
                template = schema.positive_template if positive else schema.negative_template
                result.append({
                    "id": f"{item.id} · {schema.relation} · {'+' if positive else '−'}",
                    "evidence_id": item.id, "relation": schema.relation, "positive": positive,
                    "schema": template,
                    "readable": template.replace("[HEAD]", item.head).replace("[TAIL]", item.tail),
                    "input_text": template.replace("[HEAD]", "[H]").replace("[TAIL]", "[T]") + " [SEP] " + item.model_sentence(),
                })
    return result


def link_mask(groups: list[str], mode: str) -> np.ndarray:
    if mode not in MODES:
        raise ValueError(f"Chế độ không hợp lệ: {mode}")
    mask = ~np.eye(len(groups), dtype=bool)
    if mode == "within_sentence":
        mask &= np.equal.outer(groups, groups)
    elif mode == "local":
        mask[:] = False
    return mask


def summarize_vectors(values: np.ndarray, bins: int = 32) -> list:
    """Mean-pool dimensions for display only; never used for inference."""
    return np.stack([part.mean(axis=1) for part in np.array_split(values, min(bins, values.shape[1]), axis=1)], axis=1).tolist()


def make_trace(evidence, schemas, props, weights, gates, local, global_values, final, pos, neg, mode, backend, metadata):
    scores = np.asarray(pos).reshape(len(evidence), len(schemas)) - np.asarray(neg).reshape(len(evidence), len(schemas))
    predictions = []
    for i, item in enumerate(evidence):
        order = np.argsort(-scores[i], kind="stable")
        predictions.append({"id": item.id, "head": item.head, "tail": item.tail,
                            "relation": schemas[int(order[0])].relation,
                            "margin": float(scores[i, order[0]]),
                            "gap": float(scores[i, order[0]] - scores[i, order[1]])})
    return {"backend": backend, "mode": mode, "metadata": metadata,
            "evidence": [asdict(e) for e in evidence], "relations": [s.relation for s in schemas],
            "schemas": [asdict(s) for s in schemas], "propositions": props,
            "weights": np.asarray(weights).tolist(), "gates": np.asarray(gates).reshape(-1).tolist(),
            "vectors": {"local": summarize_vectors(local), "global": summarize_vectors(global_values), "final": summarize_vectors(final)},
            "positive_logits": np.asarray(pos).reshape(len(evidence), len(schemas)).tolist(),
            "negative_logits": np.asarray(neg).reshape(len(evidence), len(schemas)).tolist(),
            "scores": scores.tolist(), "predictions": predictions}


def fingerprint(payload) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
