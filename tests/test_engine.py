from dataclasses import asdict
import json
from types import SimpleNamespace

import numpy as np
import pytest

from core import ROOT, Evidence, MOUTH, WATER, Schema, link_mask, load_schemas, propositions, strip_type_constraints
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


def test_nsr_bottleneck_checkpoint_and_run_pair_parity(inputs, tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from vendor.modeling import RelationClassifier

    evidence, schemas = inputs
    torch.manual_seed(21)
    tok_dir = tmp_path / "backbone_tok"
    tok_dir.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "the", "river", "sea", "flows", "into", "is", "."]
    (tok_dir / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tokenizer = transformers.BertTokenizer(vocab_file=str(tok_dir / "vocab.txt"), do_lower_case=True)
    tokenizer.add_special_tokens({"additional_special_tokens": ["[H]", "[T]", "[HEAD]", "[/HEAD]", "[TAIL]", "[/TAIL]"]})
    config = transformers.BertConfig(
        vocab_size=len(tokenizer), hidden_size=8, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=2,
        hidden_dropout_prob=0, attention_probs_dropout_prob=0, max_position_embeddings=256,
    )
    tokenizer.save_pretrained(tok_dir)
    config.save_pretrained(tok_dir)

    args = SimpleNamespace(
        encoder_name=str(tok_dir), hidden_size=8, dropout=0.0, max_length=256,
        ablation="none", dataset="fewrel", seed=0,
    )
    model = RelationClassifier(args, encoder_config=config, gate_type="bottleneck").eval()
    ckpt_path = tmp_path / "seed_0.pt"
    torch.save({
        "model": model.state_dict(),
        "seed": 0,
        "epoch": 2,
        "num_epochs_trained": 3,
        "args": vars(args),
        "protocol": "fewrel_dev5_v1",
        "source_split": {"train_relations": ["a seen relation"], "dev_relations": [MOUTH, WATER]},
        "dev_metrics": {"precision": 0.99, "recall": 0.98, "f1": 0.985},
    }, ckpt_path)

    engine = CheckpointEngine(str(ckpt_path))
    assert engine.metadata["gate_type"] == "bottleneck"
    assert engine.metadata["dev_f1"] == pytest.approx(0.985)
    assert engine.metadata["train_labels"] == ["a seen relation"]

    pair = engine.run_pair(evidence, schemas)
    single_global = engine.run(evidence, schemas, "global")
    single_base = engine.run(evidence, schemas, "within_sentence")
    assert pair["global"]["metadata"]["zero_shot_verified"] is True
    np.testing.assert_allclose(pair["global"]["scores"], single_global["scores"], atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(pair["within_sentence"]["scores"], single_base["scores"], atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(
        pair["global"]["encoding"]["classifier_contributions"],
        single_global["encoding"]["classifier_contributions"],
        atol=1e-6, rtol=1e-5,
    )
    np.testing.assert_allclose(
        pair["within_sentence"]["encoding"]["classifier_contributions"],
        single_base["encoding"]["classifier_contributions"],
        atol=1e-6, rtol=1e-5,
    )

    seen_schemas = [Schema.parse({"relation": "a seen relation", "positive_template": "[HEAD] x [TAIL]", "negative_template": "[HEAD] not x [TAIL]"}), schemas[0]]
    seen_res = engine.run(evidence, seen_schemas)
    assert seen_res["metadata"]["zero_shot_verified"] is False
    assert seen_res["metadata"]["seen_candidate_labels"] == ["a seen relation"]


def test_real_seed0_checkpoint_zero_shot_cases():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    seed_path = ROOT.parent / "nsr_server" / "seed_0.pt"
    if not seed_path.is_file():
        pytest.skip("seed_0.pt not present")

    cases = json.loads((ROOT / "data" / "cases.json").read_text(encoding="utf-8"))
    schemas_map = load_schemas()
    engine = CheckpointEngine(str(seed_path), "cpu")
    assert engine.metadata["gate_type"] == "bottleneck"
    assert engine.metadata["dev_f1"] == pytest.approx(0.9897541579122029, abs=1e-5)

    expected_preds = [
        ["mountain range", "operator", "heritage designation"],
        ["author", "stock exchange", "director of photography", "employer"],
        ["causative_agent_of", "ingredient_of", "is_normal_tissue_origin_of_disease"],
    ]
    for case_idx, gold in enumerate(expected_preds):
        case = cases[case_idx]
        ev = [Evidence.parse(f"E{i+1}", t) for i, t in enumerate(case["evidence"])]
        sch = [schemas_map[r] for r in case["relations"]]
        pair = engine.run_pair(ev, sch)
        for mode in ("global", "within_sentence"):
            trace = pair[mode]
            json.dumps(trace, allow_nan=False)
            assert trace["metadata"]["zero_shot_verified"] is True
            assert [p["relation"] for p in trace["predictions"]] == gold
        single = engine.run(ev, sch, "global")
        np.testing.assert_allclose(pair["global"]["scores"], single["scores"], atol=1e-6, rtol=1e-5)


def test_real_seed0_custom_zero_shot_input():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    seed_path = ROOT.parent / "nsr_server" / "seed_0.pt"
    if not seed_path.is_file():
        pytest.skip("seed_0.pt not present")

    from studio import run_studio

    config = {
        "backend": "checkpoint",
        "checkpoint": str(seed_path),
        "device": "cpu",
        "case_name": "Tự nhập (I/O)",
        "cards": [
            {"id": "E1", "marked": "[H]Apple[/H] was founded by [T]Steve Jobs[/T] in Cupertino.", "active": True},
        ],
        "schemas": [
            {
                "relation": "founded by",
                "positive_template": "[HEAD] was founded by [TAIL] .",
                "negative_template": "[HEAD] was not founded by [TAIL] .",
            },
            asdict(load_schemas()["headquarters location"]),
        ],
    }
    bundle = run_studio(config)
    json.dumps(bundle, allow_nan=False)
    trace = bundle["global"]
    assert trace["predictions"][0]["relation"] == "founded by"
    assert trace["predictions"][0]["gap"] > 10.0
    assert trace["metadata"]["zero_shot_verified"] is False
    assert trace["metadata"]["seen_candidate_labels"] == ["headquarters location"]


def test_strip_type_constraints():
    assert strip_type_constraints("[HEAD] (mountain) is in [TAIL] (mountain range) .") == "[HEAD] is in [TAIL] ."
    assert strip_type_constraints("[HEAD] is beside [TAIL] .") == "[HEAD] is beside [TAIL] ."


def test_run_studio_without_type_constraints():
    from studio import run_studio

    schemas_map = load_schemas()
    config = {
        "backend": "teaching",
        "use_type_constraints": False,
        "case_name": "Test no type constraints",
        "cards": [
            {"id": "E1", "marked": "The [H]Luma River[/H] flows into the [T]Azure Sea[/T].", "active": True},
        ],
        "schemas": [asdict(schemas_map[MOUTH]), asdict(schemas_map[WATER])],
    }
    orig_templates = [s["positive_template"] for s in config["schemas"]]
    bundle = run_studio(config)
    for tr in (bundle["global"], bundle["baseline"]):
        assert tr["metadata"]["use_type_constraints"] is False
        for p in tr["propositions"]:
            assert "(" not in p["schema"] and ")" not in p["schema"]
    assert [s["positive_template"] for s in config["schemas"]] == orig_templates


def test_real_seed0_type_constraints_toggle():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    seed_path = ROOT.parent / "nsr_server" / "seed_0.pt"
    if not seed_path.is_file():
        pytest.skip("seed_0.pt not present")

    from studio import initial_config, run_studio

    cases = json.loads((ROOT / "data" / "cases.json").read_text(encoding="utf-8"))
    schemas_map = load_schemas()
    cfg_with = initial_config(cases[0], schemas_map, default_backend="checkpoint")
    cfg_without = {**cfg_with, "use_type_constraints": False}

    b_with = run_studio(cfg_with)
    b_without = run_studio(cfg_without)
    assert b_with["global"]["metadata"]["use_type_constraints"] is True
    assert b_without["global"]["metadata"]["use_type_constraints"] is False
    assert not np.allclose(b_with["global"]["positive_logits"], b_without["global"]["positive_logits"])


def test_error_cases_and_log_insights_valid():
    cases = json.loads((ROOT / "data" / "cases.json").read_text(encoding="utf-8"))
    schemas_map = load_schemas()
    assert len(cases) == 9
    for idx, case in enumerate(cases):
        assert len(case["golds"]) == len(case["evidence"])
        for i, marked in enumerate(case["evidence"]):
            Evidence.parse(f"E{i+1}", marked)
        for rel in case["relations"]:
            assert rel in schemas_map
        if idx >= 6:
            assert case.get("category") == "error"

    insights = json.loads((ROOT / "data" / "error_log_insights.json").read_text(encoding="utf-8"))
    assert len(insights["benchmarks"]) == 4
    assert len(insights["limitations"]) == 5
    for cp in insights["confused_pairs"]:
        sample = cp["sample"]
        Evidence.parse("E1", sample["marked"])
        assert sample["gold"] in sample["relations"]
        for rel in sample["relations"]:
            assert rel in schemas_map


def test_real_seed0_log_error_cases_reproduce():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    seed_path = ROOT.parent / "nsr_server" / "seed_0.pt"
    if not seed_path.is_file():
        pytest.skip("seed_0.pt not present")

    from studio import initial_config, run_studio

    cases = json.loads((ROOT / "data" / "cases.json").read_text(encoding="utf-8"))
    schemas_map = load_schemas()
    for idx in (6, 7, 8):
        cfg = initial_config(cases[idx], schemas_map, default_backend="checkpoint")
        bundle = run_studio(cfg)
        tr = bundle["global"]
        assert tr["metadata"]["golds"] == cases[idx]["golds"]
        for i, (pred, gold) in enumerate(zip(tr["predictions"], cases[idx]["golds"])):
            assert pred["relation"] != gold, f"Case {idx} E{i+1} did not reproduce error"
        if idx in (7, 8):
            assert tr["predictions"][2]["margin"] < 0
