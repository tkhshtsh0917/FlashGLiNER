"""Per-trial input accounting for the GLiNER2 2.2.2 CPU collator."""

from collections.abc import Iterator, Mapping
from copy import copy, deepcopy
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from gliner2.processing.records import normalize_record_metadata
from gliner2.processor import SchemaTransformer
from gliner2.training import trainer as upstream

from flashgliner.harness import _temporary_attribute


@dataclass
class InputCounts:
    """Observations at collation time, including rejected batches."""

    input_rows: int = 0
    invalid_rows: int = 0
    sanitized_rows: int = 0
    incomplete_batches: int = 0
    prebuilt_batches: int = 0
    dropped_rows: int = 0
    truncated_rows: int = 0
    affected_rows: int = 0
    missing_entities: int = 0


def _missing_entities(batch):
    """Count the exact missing positions skipped by build_boundary_batch_metadata."""
    affected = missing = 0
    if len(batch.task_types) != len(batch):
        raise RuntimeError("Missing task metadata")
    for tasks, labels in zip(batch.task_types, batch.structure_labels, strict=True):
        count = 0
        for task, label in zip(tasks, labels, strict=True):
            if task != "entities" or not label or not label[0]:
                continue
            for instance in label[1]:
                for positions in instance:
                    count += sum((a, b) == (-1, -1) for a, b in positions)
        affected += int(count > 0)
        missing += count
    return affected, missing


_MIXED_ROLES = (
    "Mixed relation roles. Use head and tail together or use only custom role names."
)


def _check_source_rows(rows):
    """Inspect annotations while they are still available on the source object."""
    for row in rows:
        if isinstance(row, upstream.InputExample):
            # Relation.to_dict() can omit a reserved endpoint still present
            # on the instance. Check before the factory serializes examples.
            for relation in row.relations or ():
                roles = relation.to_dict()[relation.name]
                if (relation.head is not None and "head" not in roles) or (
                    relation.tail is not None and "tail" not in roles
                ):
                    raise RuntimeError(_MIXED_ROLES)
        elif isinstance(row, dict) and row.get("record_metadata"):
            raise RuntimeError(
                "Place record_metadata inside output in input/output records."
            )


def _check_relation_roles(schema):
    # Relation binds head and tail as constructor arguments. When custom
    # roles are present it serializes only those roles, losing the others.
    if not isinstance(schema, Mapping):
        return
    seen = {}
    for relation in schema.get("relations") or ():
        if not isinstance(relation, Mapping):
            continue
        for name, roles in relation.items():
            if isinstance(roles, Mapping):
                reserved = {"head", "tail"}.intersection(roles)
                if reserved and len(reserved) < len(roles):
                    raise RuntimeError(_MIXED_ROLES)
                keys = frozenset(roles)
                if seen.setdefault(name, keys) != keys:
                    raise RuntimeError(
                        "Inconsistent relation roles for the same relation in one row"
                    )


def _ambiguous_classifications(
    schema: Mapping, processed: Mapping, processor: SchemaTransformer
) -> bool:
    # GLiNER2 matches the first task prefix, including dropped tasks.
    tasks = schema.get("classifications") or ()
    if len(tasks) < 2:
        return False
    previous = []
    if not processor.is_training:
        # Evaluation preserves task order. Use the exact rendered prompts.
        prompts = (
            tokens[2]
            for tokens, kind in zip(
                processed["schemas"], processed["task_types"], strict=True
            )
            if kind == "classifications"
        )
        for item, prompt in zip(tasks, prompts, strict=True):
            if prompt.startswith(tuple(previous)):
                return True
            previous.append(item["task"])
        return False

    for item in tasks:
        task = item["task"]
        prompt = item.get("prompt")
        rendered = f"{task}: {prompt}" if prompt else task
        if rendered.startswith(tuple(previous)):
            return True
        # Training can shuffle or omit descriptions and examples. Check
        # possible first fragments without sampling a second time.
        if any(name.startswith(rendered + " ") for name in previous):
            desc = f"{rendered} {processor.DESC_TOKEN} "
            starts = [
                f"{desc}{label}: {text}"
                for label, text in (item.get("label_descriptions") or {}).items()
            ]
            if processor.sampling_config.synthetic_label_prob:
                starts.append(f"{desc}label ")
            starts.extend(
                f"{rendered} {processor.EXAMPLE_TOKEN} {text} {processor.OUTPUT_TOKEN} "
                for text, _ in item.get("examples") or ()
            )
            if any(
                start.startswith(name) or name.startswith(start)
                for name in previous
                for start in starts
            ):
                return True
        previous.append(task)
    return False


def _choice_sources(schema: Mapping) -> list[tuple[dict, str, bool]]:
    """Track optional scalars and literals that wrap to the same string."""
    groups = {}
    for group in schema["json_structures"]:
        for parent, fields in group.items():
            for key, value in fields.items():
                if isinstance(value, dict) and "value" in value:
                    value = value["value"]
                if value is None or value in ("", "None"):
                    column = (parent, key, str(value))
                    groups.setdefault(column, []).append(
                        (fields, value is None or value == "")
                    )

    # After wrapping, GLiNER2 deduplicates equal records, keeping the
    # first. Retain both origins on every possible survivor of a collision.
    sources = []
    for (_, key, _), cells in groups.items():
        if any(empty for _, empty in cells):
            mixed = any(not empty for _, empty in cells)
            sources.extend((fields, key, mixed) for fields, _ in cells)
    return sources


def _alignment_error(
    processed: dict, results: list, absent: list[tuple[str, bool]]
) -> str | None:
    # Sampled labels retain the wrapped objects even after field shuffling.
    for labels, result in zip(processed["structure_labels"], results, strict=True):
        task = result["task_type"]
        if task not in ("relations", "json_structures"):
            continue
        for raw, resolved in zip(labels[1], result["output"][1], strict=True):
            for field, spans in zip(raw, resolved, strict=True):
                if absent and isinstance(field, str):
                    mixed = next(
                        (flag for value, flag in absent if field is value), None
                    )
                    if mixed is not None:
                        if any(span != (-1, -1) for span in spans):
                            return "Absent choice field resolved to a real span"
                        if mixed:
                            return "Unaligned explicit value in a shared choice field"
                        continue
                values = field if isinstance(field, list) else [field]
                if values and all(v is not None and v != "" for v in values):
                    if not spans or (-1, -1) in spans:
                        return f"Unaligned explicit value in {task}"
    return None


def _record_fields_changed(schema, example):
    # The Structure round trip can discard even non-default constraints.
    # Use the inferred anchor for inputs that omit it.
    metadata = schema.get("record_metadata") or {}
    if not any(config.get("fields") for config in metadata.values()):
        return False
    converted = example.to_dict()["output"].get("record_metadata", {})
    for name, config in metadata.items():
        fields = config.get("fields") or {}
        if not fields:
            continue
        if name not in converted:
            return True
        after = converted[name]
        before = {**after, "fields": fields}
        # Normalize both sides with the same field names so that missing
        # entries get GLiNER2's effective cardinality and exclusivity.
        actual = after.get("fields") or {}
        expanded = {key: actual.get(key, {}) for key in fields}
        if normalize_record_metadata({name: before}) != normalize_record_metadata(
            {name: {**after, "fields": expanded}}
        ):
            return True
    return False


def _has_supervision(batch, i):
    # An extraction query with zero matches is still a valid negative.
    if batch.query_layouts[i].queries:
        return True
    for j, task in enumerate(batch.task_types[i]):
        if task != "classifications":
            continue
        labels = batch.structure_labels[i][j]
        choices = len(batch.schema_special_indices[i][j]) - 1
        if (
            choices > 0
            and isinstance(labels, (list, tuple))
            and len(labels) == choices
            and all(isinstance(x, (float, int)) for x in labels)
        ):
            return True
    return False


def _isolated_data(data, validate, stats):
    # The upstream factory both shuffles lists in place and edits nested
    # dictionaries during sanitization. Do not mutate the next comparison arm.
    if data is None:
        return data
    if isinstance(data, upstream.ExtractorDataset):
        # _create_dataloader enables tracking in place and never resets it.
        dataset = copy(data)
        if dataset is data:
            raise RuntimeError("Cannot isolate dataset row tracking")
        dataset.track_row_ordinals = False
        return dataset
    if not validate:
        return deepcopy(data) if isinstance(data, list) else data
    records = upstream.DataLoader_Factory.load(data, shuffle=False, validate=False)
    if not records:
        return data
    # The factory discards warnings for partially sanitized samples. Check
    # before passing the same records to the original seeded preparation.
    isolated = []
    changed_fields = 0
    for record in records:
        row = deepcopy(record)
        try:
            _check_relation_roles(row["output"])
            example = upstream.InputExample.from_dict(row)
            warnings, valid = example.sanitize()
            changed = valid and _record_fields_changed(row["output"], example)
        except (TypeError, KeyError, ValueError, AttributeError, IndexError):
            stats.invalid_rows += 1
            continue
        if not valid:
            stats.invalid_rows += 1
        elif warnings or changed:
            stats.sanitized_rows += 1
            changed_fields += int(changed)
        else:
            isolated.append(row)
    if len(isolated) != len(records):
        detail = (
            f". Record field constraints (cardinality or exclusive) would "
            f"change in {changed_fields} rows. Check record_metadata before training."
            if changed_fields
            else ""
        )
        raise RuntimeError(
            f"Input validation would remove {stats.invalid_rows} rows and "
            f"change labels in {stats.sanitized_rows} other rows{detail}"
        )
    return isolated


class InputAudit:
    """Scope the wrappers to one trainer and processor with zero loader workers."""

    def __init__(self, trainer, counts, max_missing_entities, allow_truncation):
        if max_missing_entities is not None and (
            type(max_missing_entities) is not int or max_missing_entities < 0
        ):
            raise ValueError("max_missing_entities must be a nonnegative integer")
        if type(allow_truncation) is not bool:
            raise TypeError("allow_truncation must be a bool")
        self.trainer = trainer
        self.processor = trainer.processor
        self.counts = counts
        self.limit = max_missing_entities
        self.allow_truncation = allow_truncation
        self.pending = None
        self.used = 0
        self.bindings = []

    def install(self, stack, state):
        # The partials hold bound methods. Break the cycle on every exit so
        # a completed trial cannot keep a trainer and its GPU tensors alive.
        stack.callback(self.bindings.clear)
        for obj, name, wrap in (
            (self.trainer, "_prepare_data", self.prepare),
            (self.processor, "collate_fn_train", partial(self.collate, True)),
            (self.processor, "collate_fn_inference", partial(self.collate, False)),
        ):
            if name in vars(obj):
                raise RuntimeError(f"Conflicting input method: {name}")
            wrapper = state.protect("input check")(partial(wrap, getattr(obj, name)))
            stack.enter_context(_temporary_attribute(obj, name, wrapper))
            self.bindings.append((obj, name, wrapper))

    def check(self):
        if self.trainer.config.allow_invalid_samples is not (self.limit is not None):
            raise RuntimeError(
                "allow_invalid_samples=True requires an explicit max_missing_entities "
                "budget. Omit the budget with allow_invalid_samples=False."
            )
        if self.trainer.processor is not self.processor or any(
            getattr(obj, name) is not wrapper for obj, name, wrapper in self.bindings
        ):
            raise RuntimeError("Input hooks changed during trial")

    def prepare(self, original, data, is_train=True):
        self.check()
        # load_state_dict copies weights but leaves existing gradients intact.
        # Check once on the standard train() path, outside manual backward runs.
        if is_train and any(
            p.grad is not None for p in self.trainer.model.parameters()
        ):
            raise RuntimeError(
                "Found existing gradients before training. Start a fresh run "
                "with model.zero_grad(set_to_none=True)."
            )
        if isinstance(data, Iterator):
            raise TypeError("Pass a list or dataset instead of a single-use iterator.")
        if isinstance(data, tuple):
            raise TypeError("GLiNER2 requires a list instead of a tuple.")
        validate = is_train and self.trainer.config.validate_data
        first = data[0] if isinstance(data, list) and data else data
        from_file = isinstance(first, (str, Path))
        if not from_file and data is not None:
            _check_source_rows(
                data.data if isinstance(data, upstream.ExtractorDataset) else data
            )
        stats = self.counts.train_inputs if is_train else self.counts.eval_inputs
        isolated = _isolated_data(data, validate, stats)
        # JSONL records first become available during preflight or, without
        # validation, in the loader. Never read a file twice for this check.
        if from_file and validate and isinstance(isolated, list):
            _check_source_rows(isolated)
        dataset = original(isolated, is_train=is_train)
        if from_file and not validate:
            _check_source_rows(dataset.data)
        return dataset

    def collate(self, training, original, batch, max_len=None, **kwargs):
        if not training and not kwargs.get("build_targets"):
            return original(batch, max_len=max_len, **kwargs)
        self.check()
        stats = self.counts.train_inputs if training else self.counts.eval_inputs
        if kwargs.get("on_capacity_exceeded", "raise") != "raise":
            raise RuntimeError("Trial collation requires on_capacity_exceeded='raise'")
        # Upstream evaluation defaults to a dummy row on transformation errors.
        # In tolerant mode count skips instead, but never accept a lost row.
        kwargs["error_policy"] = "raise" if self.limit is None else "skip"
        kwargs["ignore_missing_entities"] = self.limit is not None
        stats.input_rows += len(batch)
        stats.incomplete_batches += 1
        for _, schema in batch:
            _check_relation_roles(schema)
        before = stats.truncated_rows
        build = self.processor._build_outputs
        wrap = self.processor._wrap_classification_fields
        absent: list[tuple[str, bool]] = []
        error = None

        def observe_choices(schema: dict, prefix: list[str]) -> None:
            sources = _choice_sources(schema)
            wrap(schema, prefix)
            absent[:] = [
                (fields[key], mixed)
                for fields, key, mixed in sources
                if isinstance(fields[key], str)
                and fields[key].startswith("[selection]")
            ]

        def observe(processed, schema, ctx, **options):
            nonlocal error
            # Schema builders have been resolved exactly once by GLiNER2.
            # Defer the error so tolerant collation cannot swallow it.
            if schema.get("classifications") and _ambiguous_classifications(
                schema, processed, self.processor
            ):
                error = (
                    "Ambiguous classification task prefix. Use distinct task names "
                    "without overlapping prompts, descriptions or examples."
                )
            truncated = ctx.char_limit is not None
            stats.truncated_rows += int(truncated)
            results = build(processed, schema, ctx, **options)
            # A cut can legitimately remove an otherwise aligned value.
            if not truncated and error is None:
                error = _alignment_error(processed, results, absent)
            absent.clear()
            return results

        with (
            _temporary_attribute(
                self.processor, "_wrap_classification_fields", observe_choices
            ),
            _temporary_attribute(self.processor, "_build_outputs", observe),
        ):
            result = original(batch, max_len=max_len, **kwargs)
        dropped = len(batch) - len(result)
        stats.dropped_rows += dropped
        if self.limit is not None:
            affected, missing = _missing_entities(result)
            stats.affected_rows += affected
            stats.missing_entities += missing
            if training:
                self.used += missing
        stats.incomplete_batches -= 1
        if dropped:
            raise RuntimeError(f"Collation dropped {dropped} rows")
        if stats.truncated_rows != before and not self.allow_truncation:
            raise RuntimeError(
                "max_len truncated input. Check the effective length limit."
            )
        if error:
            raise RuntimeError(error)
        if self.limit is not None:
            if missing and (not training or self.used > self.limit):
                raise RuntimeError(
                    f"Too many missing entities ({missing} in this batch)"
                )
        if not training and (
            not len(result)
            or not all(_has_supervision(result, i) for i in range(len(result)))
        ):
            raise RuntimeError("Evaluation requires a supervised task in every row")
        if training:
            # Pinning reconstructs the batch but preserves these lists.
            self.pending = result.structure_labels
        return result

    def consume(self, batch):
        if not any(_has_supervision(batch, i) for i in range(len(batch))):
            raise RuntimeError(
                "Training batch contains no tasks with queries or labeled choices "
                "after augmentation"
            )
        if self.pending is None or batch.structure_labels is not self.pending:
            self.counts.train_inputs.prebuilt_batches += 1
            if self.limit is not None:
                raise RuntimeError(
                    "Expected a fresh training batch collated inside this trial. "
                    "With max_missing_entities, collate the original rows before "
                    "each use so omitted rows and missing entities can be counted."
                )
            if _missing_entities(batch)[1]:
                raise RuntimeError("Prebuilt batch contains missing entities")
        self.pending = None
