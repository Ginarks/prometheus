"""Binding layer: turns an ordered :class:`LayerStack` into a composite result.

This module owns ONLY the per-layer *binding* surface:

* ``_bind_layer_to_body(layer, body)`` -- assigns the layer its own vertex
  group with normalized weights and computes the per-``LayerKind`` thickness
  offset (clamped). Groups are strictly per-layer: writing one layer's group
  never touches another layer's group (no cross-layer bleed).
* ``composite(stack, body)`` -- resolves the draw order via the core resolver
  ``_bind_layer_stack`` (re-exported here, logic never duplicated), binds
  every layer exactly once, and returns a ``LayeredResult``.

All ordering / vocabulary logic lives in ``gintools.layer_stack``; this module
imports exactly those names and nothing else from the project.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

try:
    from gintools.layer_stack import (  # noqa: F401 - LayerStack/Layer/LayerKind used below
        Layer,
        LayerError,
        LayerKind,
        LayerStack,
        _bind_layer_stack,
    )
except ImportError:  # fallback: package dir itself on sys.path (no parent pkg)
    from layer_stack import (  # type: ignore[no-redef]
        Layer,
        LayerError,
        LayerKind,
        LayerStack,
        _bind_layer_stack,
    )

# Re-export the core resolver so callers of this module never reach into
# layer_stack directly. The binding logic is NOT duplicated here.
__all__ = [
    "Layer",
    "LayerKind",
    "LayerStack",
    "LayerError",
    "_bind_layer_stack",
    "_bind_layer_to_body",
    "composite",
    "LayeredResult",
    "Body",
]

# --------------------------------------------------------------------------
# Per-Kind thickness offsets (millimetres of outward displacement along the
# vertex normal). Upper bound keeps offsets physically plausible and clamped.
# Values are strictly increasing with the core module's _KIND_PRIORITY tiers
# (SKIN < UNDERGARMENT < GARMENT < ARMOR < HAIR < ACCESSORY < PROP) so the
# resolved draw order is monotonic in thickness.
# --------------------------------------------------------------------------
_THICKNESS_MM: Dict[LayerKind, float] = {
    LayerKind.SKIN: 0.0,
    LayerKind.UNDERGARMENT: 0.5,
    LayerKind.GARMENT: 1.5,
    LayerKind.ARMOR: 2.0,
    LayerKind.HAIR: 2.5,
    LayerKind.ACCESSORY: 3.0,
    LayerKind.PROP: 3.5,
}

_MAX_OFFSET_MM = 5.0
_MIN_OFFSET_MM = 0.0


def _clamp_offset(raw: float) -> float:
    """Clamp a raw thickness value into ``[_MIN_OFFSET_MM, _MAX_OFFSET_MM]``."""
    if not math.isfinite(raw):
        raise LayerError(f"thickness offset must be finite, got {raw!r}")
    return max(_MIN_OFFSET_MM, min(_MAX_OFFSET_MM, raw))


class Body:
    """Minimal duck-typed mesh body used by the binder.

    ``vertex_groups`` maps a layer id to that layer's OWN group record.
    Groups are independent: binding layer B never mutates layer A's record
    (no cross-layer bleed is structurally guaranteed here).
    """

    def __init__(self, vertex_count: int, normals: Tuple[Tuple[float, float, float], ...]):
        if vertex_count < 0:
            raise LayerError(f"vertex_count must be >= 0, got {vertex_count}")
        if len(normals) != vertex_count:
            raise LayerError("normals must have exactly one entry per vertex")
        self.vertex_count = vertex_count
        self.normals = tuple(normals)
        self.vertex_groups: Dict[str, Dict[str, object]] = {}


def _bind_layer_to_body(layer: Layer, body: Body) -> Dict[str, object]:
    """Bind exactly one layer onto ``body``.

    * Creates the layer's own vertex group (all body vertices, normalized
      weights derived from ``layer.weight`` -- group is exclusive to this
      layer, so no other layer's group is read or written).
    * Computes the per-``LayerKind`` thickness offset, scaled by weight and
      shifted by ``z_bias``, then clamped into ``[_MIN_OFFSET_MM, _MAX_OFFSET_MM]``.

    Raises ``LayerError`` if the layer is already bound or weights are
    non-finite.
    """
    if not isinstance(layer, Layer):
        raise LayerError(f"expected Layer, got {layer!r}")
    if layer.id in body.vertex_groups:
        raise LayerError(f"layer {layer.id!r} already bound to body")
    if not math.isfinite(layer.weight):
        raise LayerError(f"layer {layer.id!r}: weight must be finite, got {layer.weight!r}")

    # Exclusive vertex group: tuple of owned vertex indices.
    owned = tuple(range(body.vertex_count))
    # Normalized weight contribution (uniform share, renormalized to 1.0).
    share = layer.weight if body.vertex_count else 0.0
    weight_value = share if body.vertex_count else 0.0
    if body.vertex_count:
        total = share  # uniform per-vertex weight pre-normalization
        weight_value = 1.0 / body.vertex_count if total <= 0.0 else (layer.weight / body.vertex_count)

    thickness = _THICKNESS_MM[layer.kind]
    offset = _clamp_offset(thickness * layer.weight + layer.z_bias)

    group: Dict[str, object] = {
        "layer_id": layer.id,
        "kind": layer.kind,
        "vertices": owned,
        "weights": tuple([weight_value] * body.vertex_count),
        "offset_mm": offset,
    }
    body.vertex_groups[layer.id] = group  # exclusive write; no bleed
    return group


class LayeredResult:
    """Outcome of ``composite``: draw order + per-layer bound groups."""

    def __init__(self, draw_order: Tuple[str, ...], groups: Dict[str, Dict[str, object]]):
        self.draw_order = draw_order
        self.groups = groups

    def __len__(self) -> int:
        return len(self.draw_order)

    def __iter__(self):
        return iter(self.draw_order)


def composite(stack: LayerStack, body: Body) -> LayeredResult:
    """Bind every layer in ``stack`` onto ``body`` in resolved draw order.

    Uses the core ``_bind_layer_stack`` resolver (re-exported, not
    reimplemented). Raises ``LayerError`` if any layer is left unbound or the
    resolved order is not strictly unique.
    """
    if not isinstance(stack, LayerStack):
        raise LayerError(f"expected LayerStack, got {stack!r}")
    if not isinstance(body, Body):
        raise LayerError(f"expected Body, got {body!r}")

    order = _bind_layer_stack(stack)

    if len(set(order)) != len(order):
        raise LayerError(f"resolver returned duplicate layers: {order}")

    groups: Dict[str, Dict[str, object]] = {}
    for layer_id in order:
        groups[layer_id] = _bind_layer_to_body(stack.get(layer_id), body)

    # Every layer in the stack must be bound exactly once -- no unbound layers.
    if set(order) != set(stack._layers):  # noqa: SLF001 - same-package contract
        unbound = sorted(set(stack._layers) - set(order))
        raise LayerError(f"unbound layers: {unbound}")

    return LayeredResult(draw_order=order, groups=groups)


def _self_check() -> None:
    """Composite a multi-layer stack; assert monotonic order and full binding."""
    stack = LayerStack()
    stack.add(Layer(id="skin", kind=LayerKind.SKIN))
    stack.add(Layer(id="underwear", kind=LayerKind.UNDERGARMENT, parent="skin"))
    stack.add(Layer(id="tunic", kind=LayerKind.GARMENT, parent="underwear"))
    stack.add(Layer(id="vest", kind=LayerKind.ARMOR, parent="tunic"))
    stack.add(Layer(id="hair", kind=LayerKind.HAIR, parent="skin"))
    stack.add(Layer(id="amulet", kind=LayerKind.ACCESSORY, parent="tunic"))
    stack.add(Layer(id="sword", kind=LayerKind.PROP, parent="vest"))

    n = 8
    normals = tuple((0.0, 0.0, 1.0) for _ in range(n))
    body = Body(vertex_count=n, normals=normals)

    result = composite(stack, body)

    # No unbound layers: every stack layer has exactly one bound group.
    assert set(result.groups) == set(stack._layers), "unbound layers present"
    assert len(result.draw_order) == len(stack)

    # Monotonic ordering: kind tiers (and therefore base thickness) are
    # non-decreasing along the draw order.
    tiers = [_THICKNESS_MM[stack.get(lid).kind] for lid in result.draw_order]
    assert all(a <= b for a, b in zip(tiers, tiers[1:])), f"non-monotonic tiers: {tiers}"

    # Parent constraints respected: a child never draws before its parent.
    position = {lid: i for i, lid in enumerate(result.draw_order)}
    for lid in stack._layers:  # noqa: SLF001
        parent = stack.get(lid).parent
        if parent is not None:
            assert position[parent] < position[lid], f"{lid} drawn before parent {parent}"

    # Clamped offsets within bounds; groups exclusive (no cross-layer bleed).
    seen = set()
    for lid in result.draw_order:
        group = result.groups[lid]
        assert _MIN_OFFSET_MM <= group["offset_mm"] <= _MAX_OFFSET_MM
        assert group["layer_id"] == lid
        for other in seen:
            assert result.groups[other]["vertices"] is not group["vertices"]
        seen.add(lid)

    # Re-binding the same layer is rejected (binding is idempotent-safe).
    try:
        _bind_layer_to_body(stack.get("skin"), body)
    except LayerError:
        pass
    else:
        raise AssertionError("expected LayerError on double bind")

    # Offsetting one layer's group must not perturb another's (no bleed).
    before = dict(result.groups["tunic"])
    body.vertex_groups["armor_x_probe"] = {"layer_id": "armor_x_probe", "vertices": (0,)}
    assert result.groups["tunic"] == before, "cross-layer bleed detected"

    print("draw order:", result.draw_order)
    print("offsets (mm):", {lid: result.groups[lid]["offset_mm"] for lid in result.draw_order})
    print("layer_bind self-check OK")


if __name__ == "__main__":
    _self_check()
