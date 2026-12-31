"""Pure data/ordering core of the layered character architecture.

Defines the layer vocabulary (LayerKind), the immutable-ish Layer record,
the mutable LayerStack container, and the deterministic topological draw
order resolver ``_bind_layer_stack`` used by the character runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Tuple


class LayerError(RuntimeError):
    """Base error for layer-stack operations."""


class LayerCycleError(LayerError):
    """Raised when parent/child dependency edges form a cycle."""


class LayerKind(Enum):
    """Semantic category of a layer; priority defines default back-to-front."""

    SKIN = "skin"
    UNDERGARMENT = "undergarment"
    GARMENT = "garment"
    ARMOR = "armor"
    HAIR = "hair"
    ACCESSORY = "accessory"
    PROP = "prop"


# Lower number -> drawn further back.
_KIND_PRIORITY: Dict[LayerKind, int] = {
    LayerKind.SKIN: 0,
    LayerKind.UNDERGARMENT: 1,
    LayerKind.GARMENT: 2,
    LayerKind.ARMOR: 3,
    LayerKind.HAIR: 4,
    LayerKind.ACCESSORY: 5,
    LayerKind.PROP: 6,
}


@dataclass(frozen=True)
class Layer:
    """One attachable layer. ``parent`` forces this layer to draw AFTER it."""

    id: str
    kind: LayerKind
    parent: Optional[str] = None
    weight: float = 1.0
    z_bias: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise LayerError(f"layer id must be a non-empty str, got {self.id!r}")
        if not isinstance(self.kind, LayerKind):
            raise LayerError(f"layer {self.id!r}: kind must be LayerKind, got {self.kind!r}")
        if self.parent is not None and self.parent == self.id:
            raise LayerError(f"layer {self.id!r}: cannot be its own parent")
        if self.weight <= 0.0:
            raise LayerError(f"layer {self.id!r}: weight must be > 0, got {self.weight}")


@dataclass
class LayerStack:
    """Mutable collection of layers keyed by id."""

    _layers: Dict[str, Layer] = field(default_factory=dict)

    def add(self, layer: Layer) -> Layer:
        if layer.id in self._layers:
            raise LayerError(f"duplicate layer id {layer.id!r}")
        if layer.parent is not None and layer.parent not in self._layers:
            raise LayerError(
                f"layer {layer.id!r}: unknown parent {layer.parent!r}"
            )
        self._layers[layer.id] = layer
        return layer

    def remove(self, layer_id: str) -> Layer:
        layer = self._layers.pop(layer_id, None)
        if layer is None:
            raise LayerError(f"unknown layer id {layer_id!r}")
        # Detach dependent layers so the stack stays consistent.
        for other in list(self._layers.values()):
            if other.parent == layer_id:
                self._layers[other.id] = Layer(
                    id=other.id,
                    kind=other.kind,
                    parent=None,
                    weight=other.weight,
                    z_bias=other.z_bias,
                )
        return layer

    def get(self, layer_id: str) -> Layer:
        try:
            return self._layers[layer_id]
        except KeyError:
            raise LayerError(f"unknown layer id {layer_id!r}") from None

    def reorder(self, layer_id: str, *, parent: Optional[str] = ..., z_bias: float = ...) -> Layer:
        """Mutate the ordering inputs of an existing layer.

        ``parent=None`` detaches; omitting the argument keeps current value.
        """
        layer = self.get(layer_id)
        new_parent = layer.parent if parent is ... else parent
        new_bias = layer.z_bias if z_bias is ... else z_bias
        if new_parent is not None and new_parent not in self._layers:
            raise LayerError(f"layer {layer_id!r}: unknown parent {new_parent!r}")
        updated = Layer(
            id=layer.id,
            kind=layer.kind,
            parent=new_parent,
            weight=layer.weight,
            z_bias=new_bias,
        )
        self._layers[layer_id] = updated
        return updated

    def __contains__(self, layer_id: object) -> bool:
        return layer_id in self._layers

    def __len__(self) -> int:
        return len(self._layers)


def _bind_layer_stack(stack: LayerStack) -> Tuple[str, ...]:
    """Resolve a deterministic back-to-front draw order.

    Ordering rules:
      1. Parent edges: a child draws after its parent (topological constraint).
      2. LayerKind priority (skin < undergarment < garment < armor < hair <
         accessory < prop) is the primary tier.
      3. z_bias breaks ties within a tier (more negative draws earlier).
      4. id lexicographic order is the final deterministic tiebreak.

    Raises LayerCycleError on cyclic parent edges.
    """
    layers = stack._layers  # noqa: SLF001 - internal but same module

    # Kahn topological sort over parent -> child edges.
    indegree: Dict[str, int] = {lid: 0 for lid in layers}
    children: Dict[str, list] = {lid: [] for lid in layers}
    for lid, layer in layers.items():
        if layer.parent is not None:
            children[layer.parent].append(lid)
            indegree[lid] += 1

    def _sort_key(lid: str) -> Tuple[int, float, str]:
        layer = layers[lid]
        return (_KIND_PRIORITY[layer.kind], layer.z_bias, lid)

    ready = sorted((lid for lid, d in indegree.items() if d == 0), key=_sort_key)
    order: list = []
    while ready:
        lid = ready.pop(0)
        order.append(lid)
        for child in sorted(children[lid], key=_sort_key):
            indegree[child] -= 1
            if indegree[child] == 0:
                # Re-insert keeping the queue deterministically sorted.
                ready.append(child)
                ready.sort(key=_sort_key)

    if len(order) != len(layers):
        cyclic = sorted(lid for lid, d in indegree.items() if d > 0)
        raise LayerCycleError(f"layer dependency cycle involving: {cyclic}")

    return tuple(order)


def _self_check() -> None:
    stack = LayerStack()
    stack.add(Layer(id="skin", kind=LayerKind.SKIN))
    stack.add(Layer(id="underwear", kind=LayerKind.UNDERGARMENT, parent="skin"))
    stack.add(Layer(id="tunic", kind=LayerKind.GARMENT, parent="underwear", z_bias=0.1))
    stack.add(Layer(id="tunic_folds", kind=LayerKind.GARMENT, parent="tunic", z_bias=-0.2))
    stack.add(Layer(id="hair", kind=LayerKind.HAIR, parent="skin"))
    stack.add(Layer(id="sword", kind=LayerKind.PROP, parent="tunic"))

    order = _bind_layer_stack(stack)
    print("resolved order:", order)
    assert order.index("skin") < order.index("underwear")
    assert order.index("underwear") < order.index("tunic")
    assert order.index("tunic") < order.index("tunic_folds")
    assert order.index("tunic") < order.index("sword")
    assert order.index("tunic_folds") < order.index("hair")  # same tier: bias tiebreak

    # Determinism: resolving again yields the identical tuple.
    assert _bind_layer_stack(stack) == order

    cyclic = LayerStack()
    cyclic.add(Layer(id="skin", kind=LayerKind.SKIN))
    cyclic.add(Layer(id="a", kind=LayerKind.GARMENT, parent="skin"))
    # Build the cycle by mutating edges directly (bypassing add-time checks).
    cyclic._layers["skin"] = Layer(id="skin", kind=LayerKind.SKIN, parent="a")
    cyclic._layers["a"] = Layer(id="a", kind=LayerKind.GARMENT, parent="b")
    cyclic._layers["b"] = Layer(id="b", kind=LayerKind.GARMENT, parent="a")
    try:
        _bind_layer_stack(cyclic)
    except LayerCycleError as exc:
        print("cycle detected:", exc)
    else:
        raise AssertionError("expected LayerCycleError for cyclic stack")

    print("layer_stack self-check OK")


if __name__ == "__main__":
    _self_check()