"""A fresh upstream boundary extractor for each test."""

from types import SimpleNamespace

import gliner2
import pytest
import torch
from gliner2.models.boundary.engine import BoundaryExtractor
from gliner2.models.boundary.relations import TypedRelationPairGenerator

# Only the pinned 2.2.2 trainer implements the checkpointing trial contract.
collect_ignore = [] if gliner2.__version__ == "2.2.2" else ["checkpointing"]


@pytest.fixture
def extractor():
    """Keep the upstream methods but avoid constructing an encoder."""
    model = BoundaryExtractor.__new__(BoundaryExtractor)
    torch.nn.Module.__init__(model)
    model.enable_records = model.enable_relations = True
    model.relation_pair_generator = TypedRelationPairGenerator()
    model.boundary_settings = SimpleNamespace(candidate_pool="per_query")
    return model.eval()
