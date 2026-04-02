"""Deprecated legacy synapse object.

The production engine uses SynapseMatrix/SynapseBlock (event-driven sparse synapses).
This module remains for historical compatibility.
"""
from .legacy.synapse import Synapse  # noqa: F401
