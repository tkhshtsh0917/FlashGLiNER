# Train with Records

The Record patch collects candidate masks and spans for all fields in one group together. It reuses the resulting Python spans during loss calculation. On supported 2.2 releases it also derives list-loss indices from the target columns.

## Use the package

Use a dedicated process and a boundary model with `candidate_pool="per_query"`. The patch affects **all Record heads in the process** until you remove it. Shared-pool models use GLiNER2's dense Record path.

For [ModernBERT and FA2](compatibility.md#use-flashattention-2-with-modernbert), set `config.attn_implementation = "flash_attention_2"` when loading the model, before constructing the Trainer. Then use your existing Trainer and datasets.

```python
from flashgliner import fast_records

fast_records.apply()
try:
    trainer.train(train_data=train_data, eval_data=eval_data)
finally:
    fast_records.revert()
```

Keep `apply()` outside the `try` block so a failed installation does not run cleanup for another caller. Install once while the model is idle. A repeated call from the same module shares the installation. A single `revert()` removes it.

## Use a single file in Colab

If you cannot install the package, copy `flashgliner/fast_records.py` from the same revision as your project into your notebook directory. You still need GLiNER2 and PyTorch. Start the example above with `import fast_records` instead of the package import.

!!! warning "One copy per runtime"
    Restart the notebook runtime before switching between a standalone copy and the package. Remove the old import and installation cell. Both paths change the same functions, and an older copy may overwrite the current owner's functions.

## Check your training recipe

- Keep the model's existing candidate pool. Switching pools changes which candidates the model scores.
- Check for `torch.nonzero_static` before running. The patch refuses installation if the operation is absent.
- Run a short deterministic comparison in a fresh process before a full training job. Keep the same weights, examples, target order, precision and optimizer. Check candidate spans, losses, gradients, weights and random state after each update.
- In GLiNER2 2.2, set `TrainingConfig.deterministic=True` before constructing the Trainer for the comparison. Check `torch.are_deterministic_algorithms_enabled()` again after construction and immediately before measurement. Verify attention determinism separately if using FlashAttention.
- If another library changes a patched function during training, removal preserves that change and reports the conflict. Restart with one owner before resuming.

See [verification](../reference/verification.md) for the coverage of the CPU suite.

## Development checks

The [checkpointing trial](checkpointing.md) is a separate experiment. Applying the Record patch alone leaves the encoder checkpoint settings unchanged.
