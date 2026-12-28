"""Gradient checkpointing (activation checkpointing).

Normally every intermediate activation of a forward pass stays alive
in the autograd graph until ``backward()`` consumes it — memory grows
with depth x sequence length x width.  Gradient checkpointing (Chen
et al., 2016) trades compute for memory: run the segment's forward
with the graph *off* and keep only the segment input and output; when
backward reaches the segment, re-run its forward with the graph on
and backpropagate through the fresh graph on the spot.  The retained
graph shrinks from "every intermediate of the segment" to a single
node, at the cost of one extra forward per checkpointed segment
(the classic ~33% compute overhead for a full backward).

Mechanics in this engine: the checkpointed output is a Tensor whose
only parent is the segment input.  Its ``_backward`` closure performs
the recompute — rebuild the input as a fresh leaf, re-run the segment,
call ``backward`` on the recomputed output with the upstream adjoint,
and accumulate the resulting input gradient into the real input.
Parameter gradients accumulate into the shared parameter Tensors
during that inner backward, exactly as they would have without
checkpointing.  Gradients are therefore *identical*, not approximate
— the test suite pins them against the non-checkpointed path.

Two correctness details worth stating:

* **Dropout**: a segment containing Dropout draws a fresh mask on
  every forward, so a naive recompute would backpropagate through a
  different mask than the one that produced the output.  When the
  segment is a :class:`~tensorforge.nn.Module`, the bit-generator
  state of every Dropout inside it is snapshotted before the first
  forward and restored before the recompute, so the mask matches.
* **Scope**: checkpointing composes with the standard ``backward()``
  path.  It does not compose with ``backward(create_graph=True)``
  (second-order adjoints flow through per-op VJP rules, and a
  checkpoint node deliberately has none) — use it for first-order
  training, which is what it is for in production frameworks too.
"""

from __future__ import annotations

import copy

import numpy as np

from .nn import Dropout, Module
from .tensor import Tensor, _grad_enabled, no_grad


def _dropout_generators(module: Module) -> list[np.random.Generator]:
    gens: list[np.random.Generator] = []

    def visit(value):
        if isinstance(value, Dropout):
            gens.append(value.rng)
        elif isinstance(value, Module):
            for v in vars(value).values():
                visit(v)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    visit(module)
    return gens


def checkpoint(fn, x: Tensor, *args, **kwargs) -> Tensor:
    """Run ``fn(x, ...)`` with gradient checkpointing.

    ``fn`` is any callable mapping a Tensor to a Tensor — a
    TransformerBlock, an MLP, a lambda.  Returns the segment output;
    if grad mode is off or the input does not require grad, this is
    just ``fn(x, ...)`` with no overhead.
    """
    if not _grad_enabled() or not isinstance(x, Tensor) or not x.requires_grad:
        return fn(x, *args, **kwargs)

    gens = _dropout_generators(fn) if isinstance(fn, Module) else []
    states = [copy.deepcopy(g.bit_generator.state) for g in gens]

    with no_grad():
        y = fn(x, *args, **kwargs)

    out = Tensor(y.data, requires_grad=True, _parents=(x,), _op="checkpoint")

    def _backward():
        for g, state in zip(gens, states):
            g.bit_generator.state = copy.deepcopy(state)
        x2 = Tensor(x.data.copy(), requires_grad=True)
        y2 = fn(x2, *args, **kwargs)
        y2.backward(grad=out.grad.copy())
        Tensor._accumulate(x, x2.grad)

    out._backward = _backward
    return out


class CheckpointedBlock(Module):
    """Wrap a module so its forward always runs checkpointed.

    Handy for stacking: ``blocks = [CheckpointedBlock(TransformerBlock(...))
    for _ in range(n)]`` gives a deep Transformer whose retained
    activations grow with the number of *blocks*, not with the number
    of operations inside them.
    """

    def __init__(self, module: Module):
        super().__init__()
        self.module = module

    def forward(self, x: Tensor) -> Tensor:
        return checkpoint(self.module, x)
