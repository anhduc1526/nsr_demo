"""Two explicitly separate backends: numerical illustration and real G-NSR."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
from pathlib import Path
import re
import threading
from types import SimpleNamespace

import numpy as np

from core import MOUTH, ROOT, WATER, link_mask, make_trace, propositions, summarize_vectors, validate_request

GNSR_MARKERS = ("[H]", "[T]", "[HEAD]", "[/HEAD]", "[TAIL]", "[/TAIL]")


def _encoder_tag(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._")[-80:] or "model"


def _detect_gate_type(state_dict: dict) -> str:
    if "gate.0.weight" in state_dict and "gate.0.layers.0.weight" not in state_dict:
        return "bottleneck"
    if "gate.0.layers.0.weight" in state_dict:
        return "feedforward"
    raise ValueError("Không nhận diện được kiến trúc tầng gate trong checkpoint.")


def _ensure_markers(tokenizer):
    unk_id = tokenizer.unk_token_id
    ids = [tokenizer.convert_tokens_to_ids(m) for m in GNSR_MARKERS]
    if len(set(ids)) != len(GNSR_MARKERS) or (unk_id is not None and unk_id in ids):
        tokenizer.add_special_tokens({"additional_special_tokens": list(GNSR_MARKERS)})
    return tokenizer


def _load_tokenizer_and_config(checkpoint_path: Path, encoder_name: str | None):
    from transformers import AutoConfig, AutoTokenizer

    candidates: list[tuple[str | Path, bool]] = []
    sibling = checkpoint_path.parent / "tokenizer"
    if sibling.is_dir():
        candidates.append((sibling, True))
    if encoder_name:
        bundled = ROOT / "data" / "tokenizers" / _encoder_tag(encoder_name)
        if bundled.is_dir():
            candidates.append((bundled, True))
        local_dir = Path(encoder_name)
        if local_dir.is_dir():
            candidates.append((local_dir, True))
        candidates.append((encoder_name, True))
        if encoder_name.startswith("google-bert/"):
            candidates.append((encoder_name.split("/", 1)[1], True))
        candidates.append((encoder_name, False))

    for source, local_only in candidates:
        try:
            tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=local_only)
            config = AutoConfig.from_pretrained(source, local_files_only=local_only)
            return _ensure_markers(tokenizer), config
        except Exception:
            continue

    raise ValueError(
        "Không tìm thấy thư mục tokenizer/ cạnh checkpoint hoặc tokenizer của backbone trong cache local."
    )


class TeachingEngine:
    """Small deterministic, hand-designed encoder. NOT pretrained G-NSR weights."""
    metadata = {"source": "Encoder dựa trên từ khóa + phép chiếu minh họa cố định; không phải mô hình đã huấn luyện.",
                "train_labels": None, "zero_shot_verified": False}

    def run(self, evidence, schemas, mode="global"):
        validate_request(evidence, schemas)
        props = propositions(evidence, schemas)
        vectors = []
        for prop in props:
            item = next(e for e in evidence if e.id == prop["evidence_id"])
            text = item.sentence.lower()
            river = bool(re.search(r"\b(river|stream|creek)\b", item.head.lower()))
            mouth_cues = sum(cue in text for cue in ("flows into", "empties into", "mouth", "reaches", "discharges into"))
            shore_cues = sum(cue in text for cue in ("beside", "coastal", "shore", "next to", "along", "on the coast"))
            if prop["relation"] == MOUTH:
                signal = 0.15 + 0.9 * mouth_cues + (0.45 if river else -0.8) - 0.25 * shore_cues
            elif prop["relation"] == WATER:
                signal = 0.15 + 0.9 * shore_cues + (-0.4 if river else 0.4) - 0.15 * mouth_cues
            else:
                words = set(re.findall(r"[a-z]+", prop["relation"]))
                signal = -0.3 + 0.4 * len(words.intersection(re.findall(r"[a-z]+", text)))
            seed = int.from_bytes(hashlib.sha256((item.sentence + prop["relation"]).encode()).digest()[:8], "little")
            v = np.random.default_rng(seed).normal(0, 0.18, 16)
            v[0] = signal if prop["positive"] else -signal
            v[1] = 1 if prop["relation"] == MOUTH else (-1 if prop["relation"] == WATER else 0)
            v[2] = 1 if prop["positive"] else -1
            vectors.append(v)
        local = np.stack(vectors)
        weights = 1 / (1 + np.exp(-np.clip(local[:, 1:] @ local[:, 1:].T / 2 - 1.3, -30, 30)))
        weights *= link_mask([p["evidence_id"] for p in props], mode)
        global_values = weights @ local
        gates = 1 / (1 + np.exp(-(1.4 + 0.15 * np.abs(local[:, 0]))))
        if mode == "local":
            gates[:] = 1
        final = gates[:, None] * local + (1 - gates[:, None]) * global_values
        logits = final[:, 0]
        mid = len(props) // 2
        result = make_trace(evidence, schemas, props, weights, gates, local, global_values, final,
                            logits[:mid], logits[mid:], mode, "teaching", dict(self.metadata))
        # These are the actual illustrative projections, including the -1.3
        # intercept. Never label the unprojected local vector as a projection.
        query = np.column_stack([local[:, 1:] / np.sqrt(2), np.full(len(local), -1.3)])
        key = np.column_stack([local[:, 1:] / np.sqrt(2), np.ones(len(local))])
        result["encoding"] = {"kind": "teaching", "query": query.tolist(), "key": key.tolist(),
                              "implication_logits": (query @ key.T).tolist()}
        return result


def encode_inputs(tokenizer, evidence, schemas, max_length):
    """Unlabeled inference: validate every marker after truncation, row by row."""
    import torch
    props = propositions(evidence, schemas)
    encoded = tokenizer([p["input_text"] for p in props], padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt")
    markers = ("[H]", "[T]", "[HEAD]", "[/HEAD]", "[TAIL]", "[/TAIL]")
    marker_ids = [tokenizer.convert_tokens_to_ids(m) for m in markers]
    if len(set(marker_ids)) != len(markers) or tokenizer.unk_token_id in marker_ids:
        raise ValueError("Tokenizer checkpoint thiếu các entity marker của G-NSR.")
    boundaries = []
    for index, row in enumerate(encoded["input_ids"]):
        positions = []
        for marker, marker_id in zip(markers, marker_ids):
            found = (row == marker_id).nonzero(as_tuple=True)[0]
            if len(found) != 1:
                raise ValueError(f"{props[index]['id']}: token {marker} bị mất do câu dài hoặc bị lặp. Hãy rút ngắn câu/schema.")
            positions.append(found.item())
        boundaries.append(positions)
    return {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"],
            "boundaries": torch.tensor(boundaries, dtype=torch.long)}, props


def _encode_local(model, batch, include_encoding=False):
    import torch

    with torch.inference_mode():
        token = model.encoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
        count = token.shape[0]
        idx = torch.arange(count, device=token.device).unsqueeze(1)
        boundary = token[idx, batch["boundaries"]]
        relation = model.relationer(boundary[:, :2].reshape(count, -1))
        head = model.header(boundary[:, 2], boundary[:, 3])
        tail = model.tailer(boundary[:, 4], boundary[:, 5])
        entities = torch.cat([head, tail], dim=-1)
        mid = count // 2
        positive = torch.cat([model.pos_signer(relation[:mid]), model.pos_signer(entities[:mid])], dim=-1)
        negative = torch.cat([model.neg_signer(relation[mid:]), model.neg_signer(entities[mid:])], dim=-1)
        local = torch.cat([positive, negative], dim=0)
        query, key = model.proj1(local), model.proj2(local)
        imply = query @ key.T
        encoded = {"local": local, "query": query, "key": key, "imply": imply, "mid": mid}
        if include_encoding:
            lengths = batch["attention_mask"].sum(-1)
            starts = torch.minimum(batch["boundaries"][:, 2], (lengths - 12).clamp(min=0))
            context_indices = starts[:, None] + torch.arange(min(12, token.shape[1]), device=token.device)
            context_indices = torch.minimum(context_indices, (lengths - 1)[:, None])
            encoded["shared_encoding"] = {
                "head": head, "tail": tail, "relation": relation,
                "entities": entities, "query": query, "key": key,
                "implication_logits": imply, "token_vectors": token[:, :12],
                "boundary_vectors": boundary,
                "context_vectors": token[idx, context_indices],
                "context_indices": context_indices,
            }
        return encoded


def _reason_from_local(model, encoded, groups, mode="global", include_encoding=False):
    import torch

    validate_mode = link_mask(groups, mode)
    local = encoded["local"]
    imply = encoded["imply"]
    mid = encoded["mid"]
    with torch.inference_mode():
        weights = imply.sigmoid() * torch.as_tensor(validate_mode, device=local.device, dtype=local.dtype)
        global_values = weights @ local
        gates = model.gate(torch.cat([local, global_values], dim=-1))
        if mode == "local":
            gates = torch.ones_like(gates)
        final = gates * local + (1 - gates) * global_values
        logits = model.classifier(final).squeeze(-1)
        output = {"weights": weights, "gates": gates, "local": local, "global_values": global_values,
                  "final": final, "pos": logits[:mid], "neg": logits[mid:]}
        if include_encoding:
            encoding = dict(encoded["shared_encoding"])
            encoding["classifier_contributions"] = final * model.classifier.weight
            output["encoding"] = encoding
        return output


def forward_trace(model, batch, groups, mode="global", include_encoding=False):
    """Mirror vendor/modeling.py; weights[i,j] multiply source vector j for output i.

    Preserving this row convention matters: do not transpose the source code's
    matrix based on an assumed interpretation of the projection names.
    """
    encoded = _encode_local(model, batch, include_encoding=include_encoding)
    return _reason_from_local(model, encoded, groups, mode=mode, include_encoding=include_encoding)


class CheckpointEngine:
    def __init__(self, checkpoint: str, device: str = "cpu"):
        import torch
        from vendor.modeling import RelationClassifier

        path = Path(checkpoint).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"Không tìm thấy checkpoint: {path}")
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("Máy hiện tại không có CUDA khả dụng; hãy chọn CPU.")
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise ValueError(f"Không đọc được file checkpoint hoặc thiếu thư mục tokenizer/ hợp lệ: {exc}") from exc
        if not isinstance(state, dict) or not isinstance(state.get("args"), dict):
            raise ValueError("Checkpoint cần định dạng G-NSR/NSR: args và model (hoặc model_state_dict).")
        state_dict = state.get("model_state_dict") if isinstance(state.get("model_state_dict"), dict) else state.get("model")
        if not isinstance(state_dict, dict):
            raise ValueError("Checkpoint cần định dạng G-NSR/NSR: args và model (hoặc model_state_dict).")
        args = SimpleNamespace(**state["args"])
        if getattr(args, "ablation", "none") != "none":
            raise ValueError("Demo này cần checkpoint G-NSR đầy đủ (ablation='none').")
        gate_type = _detect_gate_type(state_dict)
        self.tokenizer, encoder_config = _load_tokenizer_and_config(path, getattr(args, "encoder_name", None))
        emb_weight = state_dict.get("encoder.embeddings.word_embeddings.weight")
        if emb_weight is not None and emb_weight.shape[0] != len(self.tokenizer):
            raise ValueError(
                f"Kích thước từ vựng checkpoint ({emb_weight.shape[0]}) không khớp tokenizer ({len(self.tokenizer)})."
            )
        self.model = RelationClassifier(args, encoder_config=encoder_config, gate_type=gate_type)
        try:
            self.model.encoder.resize_token_embeddings(len(self.tokenizer), mean_resizing=False)
        except TypeError:
            self.model.encoder.resize_token_embeddings(len(self.tokenizer))
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(device).eval()
        self.device = device
        self.max_length = min(getattr(args, "max_length", 512), self.model.encoder.config.max_position_embeddings)
        self.lock = threading.Lock()
        source_split = state.get("source_split") if isinstance(state.get("source_split"), dict) else {}
        train_labels = state.get("train_labels") if isinstance(state.get("train_labels"), list) else source_split.get("train_relations")
        dev_labels = state.get("dev_labels") if isinstance(state.get("dev_labels"), list) else source_split.get("dev_relations")
        dev_metrics = state.get("dev_metrics") if isinstance(state.get("dev_metrics"), dict) else {}
        dev_f1 = state.get("dev_f1") if state.get("dev_f1") is not None else dev_metrics.get("f1")
        self.metadata = {
            "checkpoint": str(path),
            "checkpoint_name": path.name,
            "dataset": getattr(args, "dataset", None),
            "protocol": state.get("protocol"),
            "encoder_name": getattr(args, "encoder_name", None),
            "gate_type": gate_type,
            "seed": state.get("seed", getattr(args, "seed", None)),
            "epoch": state.get("epoch"),
            "num_epochs_trained": state.get("num_epochs_trained"),
            "dev_f1": dev_f1,
            "train_labels": train_labels,
            "dev_labels": dev_labels,
            "device": device,
            "checkpoint_sha256": self._digest(path),
        }

    @staticmethod
    def _digest(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def _serialize_shared_encoding(self, shared_tensors, batch):
        ordinary = ("head", "tail", "relation", "entities", "query", "key")
        encoding = {key: summarize_vectors(shared_tensors[key].detach().float().cpu().numpy(), 16)
                    for key in ordinary}
        # A few unpooled coordinates let the UI show an exact worked dot
        # product. Multiplying two mean-pooled coordinates would be wrong.
        for key in ("query", "key"):
            encoding[key + "_sample"] = shared_tensors[key][:, :4].detach().float().cpu().tolist()
        for key in ("token_vectors", "boundary_vectors", "context_vectors"):
            values = shared_tensors[key].detach().float().cpu().numpy()
            n_props, n_tokens, hidden = values.shape
            encoding[key] = np.asarray(summarize_vectors(values.reshape(-1, hidden), 8)).reshape(n_props, n_tokens, -1).tolist()
        encoding["context_indices"] = shared_tensors["context_indices"].detach().cpu().tolist()
        encoding["classifier_bias"] = float(self.model.classifier.bias.detach().cpu().item())
        encoding["implication_logits"] = shared_tensors["implication_logits"].detach().float().cpu().tolist()
        encoding["boundaries"] = batch["boundaries"].detach().cpu().tolist()
        encoding["tokens"] = [self.tokenizer.convert_ids_to_tokens(ids[mask.bool()].detach().cpu().tolist())
                              for ids, mask in zip(batch["input_ids"], batch["attention_mask"])]
        encoding["hidden_size"] = self.model.encoder.config.hidden_size
        encoding["kind"] = "checkpoint"
        return encoding

    def run_pair(self, evidence, schemas, modes=("global", "within_sentence")):
        validate_request(evidence, schemas)
        batch, props = encode_inputs(self.tokenizer, evidence, schemas, self.max_length)
        batch = {key: value.to(self.device) for key, value in batch.items()}
        groups = [p["evidence_id"] for p in props]
        train_labels = self.metadata["train_labels"]
        metadata = dict(self.metadata)
        metadata["zero_shot_verified"] = isinstance(train_labels, list) and not set(train_labels).intersection(s.relation for s in schemas)
        metadata["seen_candidate_labels"] = None if train_labels is None else sorted(set(train_labels).intersection(s.relation for s in schemas))

        results = {}
        with self.lock:
            encoded = _encode_local(self.model, batch, include_encoding=True)
            base_encoding = self._serialize_shared_encoding(encoded["shared_encoding"], batch)
            for mode in modes:
                tensors = _reason_from_local(self.model, encoded, groups, mode=mode, include_encoding=True)
                encoded_tensors = tensors.pop("encoding")
                contributions = encoded_tensors["classifier_contributions"].detach().float().cpu().numpy()
                mode_encoding = dict(base_encoding)
                mode_encoding["classifier_contributions"] = np.stack(
                    [part.sum(axis=-1) for part in np.array_split(contributions, min(32, contributions.shape[-1]), axis=-1)], axis=-1
                ).tolist()
                arrays = {key: value.detach().float().cpu().numpy() for key, value in tensors.items()}
                result = make_trace(evidence, schemas, props, mode=mode, backend="checkpoint", metadata=dict(metadata), **arrays)
                result["encoding"] = mode_encoding
                results[mode] = result
        return results

    def run(self, evidence, schemas, mode="global"):
        return self.run_pair(evidence, schemas, modes=(mode,))[mode]
