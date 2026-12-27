"""Offline equivalence checks on the actual GLiNER2 micro-batch path."""

import random
from collections import Counter
from contextlib import ExitStack, nullcontext
from copy import deepcopy

import numpy as np
import pytest
import torch
from gliner2 import AutoExtractor, ExtractorConfig
from gliner2.processor import SchemaTransformer
from gliner2.training import GLiNER2Trainer, TrainingConfig
from gliner2.training.trainer import get_scheduler
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import ModernBertConfig, PreTrainedTokenizerFast

from flashgliner import fast_records


def make_trainer(tmp_path):
    assert not torch.cuda.is_available()
    words = (
        "[PAD] [UNK] [CLS] [SEP] ( ) , | . north sells tea shop name products".split()
    )
    vocab = {w: i for i, w in enumerate(words + SchemaTransformer.SPECIAL_TOKENS)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    encoder = ModernBertConfig(
        vocab_size=len(tokenizer),
        hidden_size=16,
        num_attention_heads=2,
        intermediate_size=32,
        num_hidden_layers=25,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
        cls_token_id=2,
        sep_token_id=3,
        mlp_dropout=0.1,
    )
    config = ExtractorConfig(
        architecture="boundary",
        attn_implementation="sdpa",
        boundary_head={
            "candidate_pool": "per_query",
            "boundary_dim": 16,
            "pair_dim": 16,
            "candidate_budget": 32,
            "training_candidate_budget": 32,
        },
    )
    model = AutoExtractor.from_config(
        config, tokenizer=tokenizer, encoder_config=encoder
    )
    sampling = model.processor.sampling_config
    sampling.remove_json_field_prob = 0.0
    sampling.remove_json_structure_prob = 0.0
    sampling.synthetic_entity_label_prob = 0.0
    training = TrainingConfig(
        output_dir=str(tmp_path),
        batch_size=32,
        num_workers=0,
        gradient_checkpointing=True,
        gradient_accumulation_steps=1,
        strict_training=True,
        skip_step_errors=False,
        ignore_nonfinite_losses=False,
        deterministic=True,
        fp16=False,
        bf16=False,
        fused_optimizer=False,
    )
    trainer = GLiNER2Trainer(model.train(), training)
    assert trainer.device.type == "cpu"
    assert model.encoder.config._attn_implementation == "sdpa"
    return trainer


def make_batch(trainer, extra_words=0, *, order=None):
    record = {
        "json_structures": [{"shop": {"name": "North", "products": ["tea"]}}],
        "record_metadata": {
            "shop": {
                "mode": "natural",
                "anchor": "name",
                "fields": {"products": {"cardinality": "zero_or_more"}},
            }
        },
    }
    text = "North sells tea" + " tea" * extra_words + "."
    rows = [(text, record)] + [
        (text, {"entities": {"shop": ["North"]}}) for _ in range(31)
    ]
    if order is not None:
        rows = [rows[i] for i in order]
    return trainer.processor.collate_fn_train(rows, architecture="boundary")


# Independent reference for the exact layers, including the endpoints.
RECOMPUTED = {
    0: (),
    14: (0, 2, 4, 6, 8, 9, 11, 13, 15, 16, 18, 20, 22, 24),
    25: tuple(range(25)),
}


def _bits(tensor):
    if tensor is None:
        return None
    assert torch.isfinite(tensor).all()
    return tensor.shape, tensor.dtype, tensor.detach().numpy().tobytes()


def _assert_equal(reference, actual):
    assert reference.keys() == actual.keys()
    for key, value in reference.items():
        if value != actual[key]:
            raise AssertionError(f"Bit mismatch in {key}")


def _assert_calls(counts, mode):
    assert counts == [1 + (i in RECOMPUTED[mode]) for i in range(25)]


def test_negative_controls():
    grad = torch.tensor([1.0])
    with pytest.raises(AssertionError, match="Bit mismatch in grad"):
        _assert_equal({"grad": _bits(grad)}, {"grad": _bits(grad * (1 + 1e-6))})
    # Reported GC14 with all 25 layers actually recomputed.
    with pytest.raises(AssertionError):
        _assert_calls([2] * 25, 14)


def _update(trainer, batch, step, mode):
    model = trainer.model
    calls = Counter()

    def count(layer, inputs):
        calls[layer] += 1

    layers = model.encoder.layers
    with ExitStack() as stack:
        for layer in layers:
            stack.enter_context(layer.register_forward_pre_hook(count))
        assert torch.are_deterministic_algorithms_enabled()
        loss = trainer._backward_one(batch, step, False, None)
    _assert_calls([calls[layer] for layer in layers], mode)
    assert all(layer.gradient_checkpointing for layer in layers)
    assert trainer._skip_counter.item() == 0
    assert model.record_decoder.cand_proj.weight.grad.abs().max() > 0
    embeddings = model.encoder.get_input_embeddings().weight
    assert embeddings.grad.abs().max() > 0
    assert all(layer.mlp.Wi.weight.grad.abs().max() > 0 for layer in layers)
    state = {"reported": _bits(loss)}
    state.update((k, _bits(v)) for k, v in trainer._last_train_outputs.losses.items())
    state.update((f"grad/{k}", _bits(p.grad)) for k, p in model.named_parameters())
    before = _bits(embeddings)
    assert trainer._optimizer_step()
    trainer.global_step += 1
    assert before != _bits(embeddings)
    state.update((f"model/{k}", _bits(t)) for k, t in model.state_dict().items())
    for idx, values in trainer.optimizer.state_dict()["state"].items():
        state.update((f"adam/{idx}/{k}", _bits(v)) for k, v in values.items())
    state["scheduler"] = deepcopy(trainer.scheduler.state_dict())
    state["torch"] = _bits(torch.get_rng_state())
    state["python"] = random.getstate()
    kind, keys, *tail = np.random.get_state()
    state["numpy"] = (kind, keys.tobytes(), *tail)
    return state


def _run(trainer, initial, batches, modes, trial):
    trainer.model.load_state_dict(initial)
    trainer.global_step = 0
    trainer._planned_max_steps = len(batches)
    trainer._skip_counter = trainer._loss_accum = None
    trainer.optimizer = trainer._create_optimizer()
    trainer.scheduler = get_scheduler(trainer.optimizer, "linear", len(batches), 0)
    trainer._setup_seed()
    with ExitStack() as stack:
        fast_records.apply()
        stack.callback(fast_records.revert)
        assert (
            trainer.model.record_decoder.forward_group.__func__
            is fast_records._forward_group
        )
        with trial as stats:
            results = [
                _update(trainer, batch, step, modes[step])
                for step, batch in enumerate(batches)
            ]
        if stats is not None:
            assert stats.attempted == stats.completed == Counter(modes)
            assert stats.fallbacks == Counter(outside_limits=modes.count(25))
            assert stats.switches == (4 if 0 in modes else 0)
        assert trainer.global_step == len(batches)
    return results


def test_six_updates(tmp_path):
    from flashgliner.checkpointing import Policy, measure
    from flashgliner.checkpointing.trainer import checkpoint_trial

    trainer = make_trainer(tmp_path)
    initial = deepcopy(trainer.model.state_dict())
    small, medium, large = (make_batch(trainer, i) for i in range(3))
    batches = (small, medium, large, large, medium, small)
    policy = Policy(gc0=(measure(small),), gc14=(measure(medium),))
    assert measure(large) is not None
    auto = (0, 14, 25, 25, 14, 0)
    full = (25,) * 6
    reference = _run(trainer, initial, batches, full, nullcontext())

    def compare(modes, trial):
        actual = _run(trainer, initial, batches, modes, trial)
        for left, right in zip(reference, actual, strict=True):
            _assert_equal(left, right)

    compare(full, nullcontext())
    compare(
        (14,) * 6,
        checkpoint_trial(trainer, policy, expected_batches=6, fixed14=True),
    )
    compare(auto, checkpoint_trial(trainer, policy, expected_batches=6))
    compare(full, nullcontext())
