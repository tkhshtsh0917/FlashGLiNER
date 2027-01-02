# Compare one request before timing

Use a request you actually serve. First check that the predictions stay
the same. Then look for work the adapters handled. A match alone tells
you nothing about the time saved.

## Get the example

[Install the release wheel](../install.md#from-github-releases) with
`gliner2==2.2.2` in a fresh environment. Download the matching source
distribution (`flashgliner-0.5.0.tar.gz`) from the same release. GitHub’s
automatic source archives have different checksums. Verify both files against
`SHA256SUMS`. Copy
[`examples/verify_inference.py`](https://github.com/tkhshtsh0917/FlashGLiNER/blob/v0.4.0/examples/verify_inference.py)
from the unpacked source distribution next to your script. The wheel installs the library only.

Pick **one** of the examples below. Each uses CPU and downloads a pinned
public model on first use. For offline runs, replace `snapshot_download(...)`
with the path to the corresponding local model directory. Keep the
checkpoint's candidate pool, word splitter and attention backend.
[Span models](compatibility.md#check-the-model-first) should use GLiNER2
directly.

## Shared pool with Fastino

Save this as `compare.py` and run `python compare.py`. Expect
`relations` in `enabled` and `records.pool` in `fallbacks`. The shared
pool keeps Record decoding upstream even when you request group decoding.

```python
from gliner2 import AutoExtractor
from huggingface_hub import snapshot_download
from verify_inference import compare_request

folder = snapshot_download(
    "fastino/gliner2.5-base-v1",
    revision="07d99c0ba5d15cb3b24e0a236fa99bdd4ef87a5c",
    allow_patterns=["*.json", "*.txt", "*.model", "model.safetensors"],
)
model = AutoExtractor.from_pretrained(
    folder, map_location="cpu", attention_backend="standard"
).eval()


def request(extractor):
    schema = extractor.create_schema()
    schema.relations(["works_for"])
    return extractor.extract(
        "Alice Brown works for North Pine in Boston.",
        schema,
        include_spans=True,
        include_confidence=True,
    )


for report in compare_request(model, request):
    print(report)
```

## Per-query pool with Japanese ModernBERT

Use the [Japanese 130M checkpoint](https://huggingface.co/tkhshtsh0917/gliner2.5-ja-modernbert-130m/tree/035c6c8db5192cdbbd760397bf6fdc0932fa7ebe)
with Japanese labels and Sudachi mode C. Install the tokenizer and its
core dictionary in the same environment.

```bash
python -m pip install "sudachipy==0.7.0" "sudachidict-core==20261015"
```

Save this as `compare.py` and run `python compare.py`. Check
`cache_lookups` in both reports and `nonempty_groups` in the second.

```python
from gliner2 import AutoExtractor
from huggingface_hub import snapshot_download
from sudachipy import Dictionary, SplitMode
from verify_inference import compare_request

tokenizer = Dictionary(dict="core").tokenizer()


def split_words(text, lower=True):
    for token in tokenizer.tokenize(text, SplitMode.C):
        word = token.surface()
        if word.strip():
            yield (word.lower() if lower else word), token.begin(), token.end()


folder = snapshot_download(
    "tkhshtsh0917/gliner2.5-ja-modernbert-130m",
    revision="035c6c8db5192cdbbd760397bf6fdc0932fa7ebe",
    allow_patterns=["*.json", "*.txt", "*.model", "model.safetensors"],
)
model = AutoExtractor.from_pretrained(
    folder, map_location="cpu", word_splitter=split_words
).eval()


def request(extractor):
    schema = extractor.create_schema()
    job = schema.structure("求人情報", mode="natural", anchor="職種")
    job.field("職種", dtype="str")
    job.field("企業", dtype="str", cardinality="optional_one")
    job.field("勤務地", dtype="list", cardinality="zero_or_more")
    schema.relations(["所在地"])
    return extractor.extract(
        "株式会社北風は東京と大阪で営業スタッフを募集しています。",
        schema,
        include_spans=True,
        include_confidence=True,
    )


for report in compare_request(model, request):
    print(report)
```

## Read the two reports

In a CPU check with GLiNER2 2.2.2, PyTorch 2.14.1 and Transformers
5.20.2, both pinned examples matched their respective upstream outputs.
Here is how we chose what to investigate next.

| Request | Default adapters | With group decoding | Interpretation |
| --- | --- | --- | --- |
| Fastino | 1 compact pair | 1 compact pair, `group_decode.pool` | Only the relation adapter ran. There is little pair metadata to batch here. |
| Japanese job posting | 128 compact pairs, 4 lookups, 0 hits | Same pairs and lookups, 1 nonempty group | Group decoding handled work. Neither setting reused a score on this input. |

A fallback can occur during setup. For example, `records.pool` appears
in the Fastino reports because the shared pool prevents installation
of the Record adapter. The request itself asks only for relations.

These are observations on two inputs. Use the counts from your own run
to choose workloads for timing. A different count alone does not imply a
regression.

## Use your own input

Start a fresh Python process or restart your notebook kernel. Skip any
cell or startup code that calls `fast_records.apply()`, including the
[standalone notebook version](training.md#use-a-single-file-in-colab).
This training patch affects every Record head in the process.
`compare_request` leaves it active, so even the two baseline calls
can use patched code.

Keep GLiNER2's default `strict_extraction=True`. With `False`, GLiNER2
can turn a decoding error into an empty prediction (`{}`). If the
baseline is also empty, the comparison can pass despite the error.

Strict extraction covers decoding. GLiNER2 can still warn about a failed
transformation and substitute an input during preprocessing. If you see
a preprocessing warning or a substituted row, pause the comparison and
timing even when all predictions match. Inspect the original request first.

Set `include_spans=True` and `include_confidence=True` in the extraction
call so both positions and scores are part of the comparison.
Pass an idle, unwrapped boundary extractor in evaluation mode. Replace
`request` with a function that calls its argument once and returns the
full prediction dictionary or list. Use identical inputs, schema, order,
thresholds, precision and backend each time. Build a fresh schema if your
code modifies it. Avoid one-shot iterators, cached responses, randomness
and side effects. Let exceptions propagate.

Each successful comparison makes ten serial calls.

| Calls | Configuration |
| --- | --- |
| 1, 2 | GLiNER2 alone, twice |
| 3, 4 | Default adapters, then GLiNER2 after removal |
| 5, 6 | Defaults with diagnostics, then after removal |
| 7, 8 | Group decoding enabled, then after removal |
| 9, 10 | Group decoding with diagnostics, then after removal |

The example compares ordered JSON bytes, including spans and confidence
scores, and rejects nonfinite numbers. It compares requested and enabled
adapters and fallback counts with and without diagnostics for each setting.
It returns two summaries without input text or predictions. These checks
cover the returned output for this request. They cannot establish that
internal candidates match or that the model's answers are correct.

## Decide what to time

| Observation | Next step |
| --- | --- |
| The two upstream calls disagree or upstream output is invalid | Pause. Reproduce the baseline before attributing a change to FlashGLiNER. |
| An adapter changes the output, diagnostics change the status, or the check after removal fails | Stop. Investigate the first reported stage before using that configuration. Use a fresh process if cleanup failed. |
| An adapter was requested but absent from `enabled` | Read the [fallback reason](../reference/api.md#fallbacks). Keep unrelated adapters separate in your decision. |
| An adapter was enabled but its counters are zero | Try another representative input. Some calls can still go upstream. |
| `compact_calls` is positive but `compact_pairs` is zero | The compact path returned no candidate pairs. Final prediction counts alone can hide rejected candidates. |
| `cache_lookups` is positive but `cache_hits` is zero | No score was reused. A hit rate is undefined when there are no lookups. |
| `eligible_groups` is positive but `nonempty_groups` is zero | All eligible groups were empty. Nonempty groups can also produce no final predictions. |
| Output matches and the relevant counters show work | Collect timings separately. Compare upstream with defaults, then defaults with group decoding. |

Repeat on sparse and dense inputs. [Time your workload](../reference/verification.md#measure-your-workload)
with diagnostics off and one context per block. The comparison itself
includes setup, JSON conversion and extra calls. Its runtime cannot
measure a speedup.
