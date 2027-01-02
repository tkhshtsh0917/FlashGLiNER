# Sources and changes

FlashGLiNER is distributed under the Apache License 2.0. The distributions include `LICENSE` for FlashGLiNER and `LICENSE-gliner2` for the upstream implementation.

## Upstream code

The following adaptations come from [fastino-ai/GLiNER2](https://github.com/fastino-ai/GLiNER2). Source annotations identify the adapted functions and changes.

| Module | Source and modifications |
| --- | --- |
| `fast_records.py` | Boundary `records.py`. Adapted `RecordHead.forward_group` from 2.0.0 and list BCE from 2.2.0. Collect spans in bulk and derive positive and negative column indices from Python targets. |
| `fast_relations.py` | Boundary `relations.py` from 2.1.0 and 2.2.0. Keep version-specific proposal selection and transfer compact metadata in one operation. |
| `fast_decode.py` | Boundary `records.py` from 2.1.0 and 2.2.0. Retain row-wise ranking and read selected groups in bulk. |
| `checkpointing/_auxiliary.py` | `BoundaryExtractorModel._record_loss` in GLiNER2 2.2.2, `gliner2/models/boundary/model.py`. Preserve the reduction order, check group capacity and propagate errors instead of skipping failed groups. |

Source versions describe code provenance. The supported runtime versions are listed in [installation](../install.md).

## Changes

The [changelog on GitHub](https://github.com/tkhshtsh0917/FlashGLiNER/blob/v0.5.0/CHANGELOG.md) is also available in the source distribution.

--8<-- "CHANGELOG.md:3:"
