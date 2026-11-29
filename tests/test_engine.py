from dataclasses import asdict
import json
from types import SimpleNamespace

import numpy as np
import pytest

from core import Evidence, MOUTH, WATER, Schema, link_mask, load_schemas, propositions
from engines import CheckpointEngine, TeachingEngine, encode_inputs, forward_trace


@pytest.fixture
def inputs():
    evidence = [Evidence.parse("E1", "The [H]Luma River[/H] flows into the [T]Azure Sea[/T]."),
                Evidence.parse("E2", "[H]Bellport[/H] is beside the [T]Azure Sea[/T].")]
    schemas = load_schemas()
    return evidence, [schemas[MOUTH], schemas[WATER]]


@pytest.mark.parametrize("text", ["No markers.", "[H]A[/H] and [T][/T]", "[H]A [T]B[/H][/T]",
                                       "[H]A[/H] [H]B[/H] [T]C[/T]", "[H]A[/H] [T]B[/T] [SEP]"])
def test_reject_bad_markers(text):
    with pytest.raises(ValueError):
        Evidence.parse("E1", text)


def test_schema_rejects_reserved_markers():
    with pytest.raises(ValueError):
        Schema.parse({"relation":"x", "positive_template":"[HEAD] [TAIL] [H]", "negative_template":"[HEAD] [TAIL]"})


def test_teaching_trace_is_deterministic_json_and_masked(inputs):
    evidence, schemas = inputs
    engine = TeachingEngine()
    trace = engine.run(evidence, schemas)
    assert trace == engine.run(evidence, schemas)
    json.dumps(trace, allow_nan=False)
    assert trace["backend"] == "teaching"
    assert trace["metadata"]["zero_shot_verified"] is False
    assert len(trace["propositions"]) == 8
    assert np.all(np.diag(trace["weights"]) == 0)
    assert trace["predictions"][0]["relation"] == MOUTH
    assert trace["predictions"][1]["relation"] == WATER
    projection_logits = np.asarray(trace["encoding"]["query"]) @ np.asarray(trace["encoding"]["key"]).T
    np.testing.assert_allclose(projection_logits, trace["encoding"]["implication_logits"], atol=1e-12)
    display_weights = 1 / (1 + np.exp(-projection_logits))
    np.fill_diagonal(display_weights, 0)
    np.testing.assert_allclose(trace["weights"], display_weights, atol=1e-12)
    baseline = engine.run(evidence, schemas, "within_sentence")
    groups = [p["evidence_id"] for p in trace["propositions"]]
    for i,g1 in enumerate(groups):
        for j,g2 in enumerate(groups):
            if g1 != g2:
                assert baseline["weights"][i][j] == 0
    single = engine.run(evidence[:1], schemas, "within_sentence")
    np.testing.assert_allclose(single["scores"][0], baseline["scores"][0])
    assert not np.allclose(trace["scores"], baseline["scores"])


@pytest.fixture
def tiny_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from vendor.modeling import RelationClassifier
    torch.manual_seed(20)
    assets = tmp_path / "tokenizer"
    assets.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "the", "river", "sea", "flows", "into", "is", "."]
    (assets / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tokenizer = transformers.BertTokenizer(vocab_file=str(assets / "vocab.txt"), do_lower_case=True)
    tokenizer.add_special_tokens({"additional_special_tokens":["[H]", "[T]", "[HEAD]", "[/HEAD]", "[TAIL]", "[/TAIL]"]})
    config = transformers.BertConfig(vocab_size=len(tokenizer), hidden_size=8, intermediate_size=16,
                                     num_hidden_layers=1, num_attention_heads=2,
                                     hidden_dropout_prob=0, attention_probs_dropout_prob=0, max_position_embeddings=256)
    args = SimpleNamespace(encoder_name="unused", hidden_size=8, dropout=0., max_length=256, ablation="none", dataset="synthetic-test")
    model = RelationClassifier(args, encoder_config=config).eval()
    tokenizer.save_pretrained(assets)
    config.save_pretrained(assets)
    path = tmp_path / "best.pt"
    torch.save({"args":vars(args), "model_state_dict":model.state_dict(), "train_labels":["a seen relation"], "epoch":1}, path)
    return model, tokenizer, path


def test_trace_matches_original_forward_and_checkpoint_roundtrip(inputs, tiny_checkpoint):
    import torch
    evidence, schemas = inputs
    model, tokenizer, path = tiny_checkpoint
    batch, props = encode_inputs(tokenizer, evidence, schemas, 256)
    with torch.inference_mode():
        expected = model(**batch).logits
    trace = forward_trace(model, batch, [p["evidence_id"] for p in props])
    torch.testing.assert_close(trace["pos"] - trace["neg"], expected, atol=1e-6, rtol=1e-5)
    engine = CheckpointEngine(str(path))
    result = engine.run(evidence, schemas)
    np.testing.assert_allclose(np.asarray(result["scores"]).ravel(), expected.numpy(), atol=1e-6, rtol=1e-5)
    assert result["metadata"]["zero_shot_verified"] is True
    assert len(result["metadata"]["checkpoint_sha256"]) == 64
    assert result["encoding"]["kind"] == "checkpoint"
    assert len(result["encoding"]["tokens"]) == 8
    assert len(result["encoding"]["head"]) == 8
    assert result["encoding"]["hidden_size"] == 8
    assert len(result["encoding"]["boundaries"][0]) == 6
    with torch.inference_mode():
        original_tokens = model.encoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
    np.testing.assert_allclose(result["encoding"]["token_vectors"], original_tokens[:, :12].numpy(), atol=1e-6, rtol=1e-5)
    rows = torch.arange(len(props)).unsqueeze(1)
    context_indices = torch.tensor(result["encoding"]["context_indices"])
    np.testing.assert_allclose(result["encoding"]["context_vectors"], original_tokens[rows, context_indices].numpy(), atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(result["encoding"]["boundary_vectors"], original_tokens[rows, batch["boundaries"]].numpy(), atol=1e-6, rtol=1e-5)
    contributions = np.asarray(result["encoding"]["classifier_contributions"])
    expected_logits = np.concatenate([np.asarray(result["positive_logits"]).ravel(), np.asarray(result["negative_logits"]).ravel()])
    np.testing.assert_allclose(contributions.sum(-1) + result["encoding"]["classifier_bias"], expected_logits, atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(result["weights"]) @ np.asarray(result["vectors"]["local"]), result["vectors"]["global"], atol=1e-6, rtol=1e-5)
    with torch.inference_mode():
        expected_query = model.proj1(trace["local"]).numpy()
        expected_key = model.proj2(trace["local"]).numpy()
    np.testing.assert_allclose(result["encoding"]["query_sample"], expected_query[:, :4], atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(result["encoding"]["key_sample"], expected_key[:, :4], atol=1e-6, rtol=1e-5)
    raw = np.asarray(result["encoding"]["implication_logits"])
    expected_weights = 1 / (1 + np.exp(-raw))
    np.fill_diagonal(expected_weights, 0)
    np.testing.assert_allclose(result["weights"], expected_weights, atol=1e-6, rtol=1e-5)
    baseline = engine.run(evidence, schemas, "within_sentence")
    single = engine.run(evidence[:1], schemas, "within_sentence")
    np.testing.assert_allclose(single["scores"][0], baseline["scores"][0], atol=1e-6, rtol=1e-5)


def test_truncated_marker_is_a_validation_error(inputs, tiny_checkpoint):
    _, tokenizer, _ = tiny_checkpoint
    with pytest.raises(ValueError, match="token"):
        encode_inputs(tokenizer, *inputs, max_length=8)


def test_checkpoint_never_accepts_missing_assets(tmp_path):
    pytest.importorskip("torch")
    path = tmp_path / "best.pt"
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="tokenizer"):
        CheckpointEngine(str(path))
