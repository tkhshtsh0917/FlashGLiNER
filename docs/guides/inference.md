# Extract relations and Records

Start with a GLiNER2 `BoundaryExtractor` in evaluation mode. The context temporarily changes methods on this instance. Enter once before the first request and exit after the last request finishes.

Check [which features apply to your model](compatibility.md). Shared-pool models keep upstream Record decoding.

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
assert request(model) == reference
with inference_harness(model) as session:
    assert request(session.model) == reference
    print(session.enabled, dict(session.fallbacks))
assert request(model) == reference
```

This compares the ordered output twice before acceleration, inside the context and after removal. Inspect `session.enabled` and the [fallback counters](../reference/api.md#fallbacks) to see what was installed or skipped. To verify a particular optimization ran, trace the adapter call on a representative input. A request can score many candidates and return no relations. A shared-pool model can return Records without running the Record adapters.

!!! note "Check offsets against the original text"
    GLiNER2 2.1.0 may append a period during preprocessing, including after a Japanese full stop (`。`). A prediction that reaches this extra character can end one position past the original text. FlashGLiNER preserves upstream offsets. If your application slices the input, verify that each reported span is in bounds and that the slice matches the returned text.

## Trace one request

For a diagnostic run on the dedicated extractor above, temporarily count
entries into the compact relation generator. This example uses a private
method of the current adapter. Keep the probe outside timing loops.

```python
from unittest.mock import patch

with inference_harness(model) as session:
    generator = model.relation_pair_generator
    if "relations" in session.enabled:
        with patch.object(generator, "_compact", wraps=generator._compact) as compact:
            prediction = request(model)
            print("Compact calls", compact.call_count)
    else:
        prediction = request(model)
    print("Installed", session.enabled)
    print("Fallbacks", dict(session.fallbacks))

assert prediction == reference
```

A positive count shows that the compact generator ran. Routed or noncompact
calls can still go upstream. Check the fallback counters separately. The
final number of predictions cannot tell you how many candidates were scored.
Both contexts remove their temporary changes on exit.

## Group decoding

Set `group_decode=True` to read probabilities and field choices together for nonexclusive Record groups. Each row keeps its original scoring and tie order. Exclusive fields still use the upstream group decoder.

```python
with inference_harness(model, group_decode=True) as session:
    assert request(session.model) == reference
    print(dict(session.fallbacks))
```

Try this on sparse and dense requests. Savings depend on how many candidates the model evaluates. A long document with few predicted Records may benefit less than a shorter, denser one.

## Keep custom behavior

- Pass the unwrapped upstream instance. A compiled wrapper or subclass fails the entry check.
- If you supply your own relation generator, use `relations=False`.
- For a custom Record decoder, disable both `records` and `group_decode`.
- Use one owner per extractor. Finish in-flight requests before changing settings, sharing the instance or starting training.

Read the [fallback counters](../reference/api.md#fallbacks) to see which paths used the original implementation.
