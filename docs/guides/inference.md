# Extract relations and Records

Start with a GLiNER2 `BoundaryExtractor` in evaluation mode. The context temporarily changes methods on this instance. Enter once before the first request and exit after the last request finishes.

Check [which features apply to your model](compatibility.md). Shared-pool models keep upstream Record decoding.

For an end-to-end check, [compare one request](compare.md) with both
default and group decoding settings on a public model.

## Compare the same request

This example assumes you have loaded `model`, a Japanese or multilingual boundary extractor with relation and Record heads and `candidate_pool="per_query"`. It asks for a shop, its location and the products it sells. The [Fastino base-v1 example](compatibility.md#run-a-relation-request) uses a shared pool and exercises only the relation adapter.

```python
import json
from flashgliner import inference_harness

model.eval()
schema = model.create_schema()
shop = schema.structure("店", mode="natural", anchor="名称")
shop.field("名称", dtype="str")
shop.field("場所", dtype="str", cardinality="optional_one")
shop.field("商品", dtype="list", cardinality="zero_or_more")
schema.relations(["所在地"])


def request(extractor):
    result = extractor.extract(
        "東京の青空店はリンゴを販売しています。",
        schema,
        include_spans=True,
        include_confidence=True,
    )
    return json.dumps(result, ensure_ascii=False, allow_nan=False).encode()


reference = request(model)
if request(model) != reference:
    raise RuntimeError("Upstream predictions differ. Check reproducibility first.")
with inference_harness(model) as session:
    if request(session.model) != reference:
        raise ValueError("Predictions changed inside the context")
    print(session.enabled, dict(session.fallbacks))
if request(model) != reference:
    raise ValueError("Predictions changed after removal")
```

This compares the ordered output twice before acceleration, inside the context and after removal. Inspect `session.enabled` and the [fallback counters](../reference/api.md#fallbacks) to see what was installed or skipped. To verify a particular optimization ran, [count the work on a representative input](#trace-one-request). A request can score many candidates and return no relations. A shared-pool model can return Records without running the Record adapters.

!!! note "Check offsets against the original text"
    GLiNER2 2.1.0 may append a period during preprocessing, including after a Japanese full stop (`。`). A prediction that reaches this extra character can end one position past the original text. FlashGLiNER preserves upstream offsets. If your application slices the input, verify that each reported span is in bounds and that the slice matches the returned text.

## Trace one request

Run [the comparison above](#compare-the-same-request) first to define
`model`, `request` and `reference`. Keep the default adapters and add
diagnostics for one request. The group counters stay at zero until
you opt in to [group decoding](#group-decoding).

```python
from flashgliner.diagnostics import InferenceDiagnostics

stats = InferenceDiagnostics()
with inference_harness(model, diagnostics=stats) as session:
    prediction = request(session.model)

if prediction != reference:
    raise ValueError("Predictions changed with diagnostics")
print("Installed", session.enabled)
print("Fallbacks", dict(session.fallbacks))
counts = stats.snapshot()
print(counts)
if counts["cache_lookups"]:
    print("Score reuse", counts["cache_hits"] / counts["cache_lookups"])
```

| Question | How to read the result |
| --- | --- |
| Did the relation adapter do work even though I got no relations? | A positive `compact_pairs` means it returned candidate pairs. If only `compact_calls` is positive, it returned empty batches. Check `relations.routed` and `relations.noncompact` for calls handled upstream. |
| Did a Record reuse a score? | `cache_hits` counts repeat lookups. Looking up the same key three times while decoding one sample gives three lookups and two hits. The next sample starts with an empty cache. A shared pool skips the cache altogether, even when Records appear in the output. |
| Should I time group decoding? | Start with requests where `nonempty_groups` is positive. An eligible group can be empty, and a nonempty group can still produce no output. An exclusive field sends its whole group upstream. |

Use a fresh collector for each context and run requests serially. Several
requests in one context contribute to the same totals. Read the
[diagnostic counters](../reference/api.md#inferencediagnostics) only after a
successful exit. Let errors propagate out of the context.

Repeat timing runs **without** `diagnostics`. Compare identical inputs,
feature settings and ordered outputs. To test a feature, vary just that
switch. Python counts alone cannot establish elapsed time, GPU transfers
or which attention kernel ran.

## Group decoding

Start with the [same request and reference](#compare-the-same-request).
Set `group_decode=True` to read probabilities and field choices together for nonexclusive Record groups. Each row keeps its original scoring and tie order. Exclusive fields still use the upstream group decoder.

```python
with inference_harness(model, group_decode=True) as session:
    if request(session.model) != reference:
        raise ValueError("Predictions changed inside the context")
    print(dict(session.fallbacks))
```

To trace this configuration, add `group_decode=True` to the context in
[Trace one request](#trace-one-request) and use a fresh collector.

Try this on sparse and dense requests. Savings depend on how many candidates the model evaluates. A long document with few predicted Records may benefit less than a shorter, denser one.

## Keep custom behavior

- Pass the unwrapped upstream instance. A compiled wrapper or subclass fails the entry check.
- If you supply your own relation generator, use `relations=False`.
- For a custom Record decoder, disable both `records` and `group_decode`.
- Use one owner per extractor. Finish in-flight requests before changing settings, sharing the instance or starting training.

Read the [fallback counters](../reference/api.md#fallbacks) to see which paths used the original implementation.
