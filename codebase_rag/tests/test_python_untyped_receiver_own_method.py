"""A Python call on a receiver nothing typed never binds the caller's own method.

`self.writer.submit(self._run, n)` inside `Watcher.submit` calls `submit` on
`self.writer`, a parameter's value, yet the bare-name fallback bound the name to
the enclosing class's own `submit`: a self-call edge, resolved `heuristic`.
Only `self` is the class's instance. The callback handed over stays a
REFERENCES edge: nothing is known to run it.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.test_rename_op import RecordedGraph, _index, _write

FILES = {
    "watcher.py": (
        "class Watcher:\n"
        "    def __init__(self, writer):\n"
        "        self.writer = writer\n\n"
        "    def submit(self, n):\n"
        "        return self.writer.submit(self._run, n)\n\n"
        "    def _run(self, n):\n"
        "        return n\n\n"
        "    def direct(self):\n"
        "        return self._run(1)\n\n"
        "    def via_pool(self, pool, n):\n"
        "        return pool.submit(self._run, n)\n"
    ),
    # An ancestor's method is no likelier a target than the class's own.
    "inherited.py": (
        "class Base:\n"
        "    def enqueue(self, n):\n"
        "        return n\n\n\n"
        "class Child(Base):\n"
        "    def __init__(self, writer):\n"
        "        self.writer = writer\n\n"
        "    def push(self, n):\n"
        "        return self.writer.enqueue(n)\n"
    ),
    # A receiver the class's own code typed still resolves through its type.
    "typed.py": (
        "class Helper:\n"
        "    def ship(self, n):\n"
        "        return n\n\n\n"
        "class Built:\n"
        "    def __init__(self):\n"
        "        self.helper = Helper()\n\n"
        "    def ship(self, n):\n"
        "        return self.helper.ship(n)\n\n\n"
        "class Annotated:\n"
        "    def __init__(self, helper: Helper):\n"
        "        self.helper: Helper = helper\n\n"
        "    def ship(self, n):\n"
        "        return self.helper.ship(n)\n\n\n"
        "class Parameter:\n"
        "    def ship(self, other: Helper, n):\n"
        "        return other.ship(n)\n\n\n"
        "class Selfish:\n"
        "    def relay(self, n):\n"
        "        return n\n\n"
        "    def again(self, n):\n"
        "        return self.relay(n)\n"
    ),
    # A name the caller's class does not define keeps its name-only guess.
    "elsewhere.py": (
        "class Sink:\n"
        "    def drain(self, n):\n"
        "        return n\n\n\n"
        "class Source:\n"
        "    def pump(self, sink, n):\n"
        "        return sink.drain(n)\n"
    ),
}


@pytest.fixture(scope="module")
def graph(tmp_path_factory: pytest.TempPathFactory) -> RecordedGraph:
    root = tmp_path_factory.mktemp("untypedrecv") / "untypedp"
    for rel, text in FILES.items():
        _write(root, rel, text)
    return _index(root, MagicMock())


def _edges(graph: RecordedGraph, rel_type: str, caller: str) -> dict[str, str]:
    return {
        dst.removeprefix(f"{graph.project}."): str(props.get("resolution"))
        for src, rel, dst, props in graph.edges
        if rel == rel_type and src == f"{graph.project}.{caller}"
    }


def test_an_untyped_attribute_receiver_is_not_the_enclosing_class(
    graph: RecordedGraph,
) -> None:
    assert "watcher.Watcher.submit" not in _edges(
        graph, "CALLS", "watcher.Watcher.submit"
    )


def test_an_untyped_parameter_receiver_is_not_the_enclosing_class(
    graph: RecordedGraph,
) -> None:
    assert "watcher.Watcher.submit" not in _edges(
        graph, "CALLS", "watcher.Watcher.via_pool"
    )


@pytest.mark.parametrize(
    "caller", ["watcher.Watcher.submit", "watcher.Watcher.via_pool"]
)
def test_a_callback_handed_to_an_untyped_receiver_is_only_referenced(
    graph: RecordedGraph, caller: str
) -> None:
    assert _edges(graph, "REFERENCES", caller) == {"watcher.Watcher._run": "exact"}
    assert "watcher.Watcher._run" not in _edges(graph, "CALLS", caller)


def test_a_self_call_beside_the_callback_stays_exact(graph: RecordedGraph) -> None:
    assert _edges(graph, "CALLS", "watcher.Watcher.direct") == {
        "watcher.Watcher._run": "exact"
    }


def test_an_untyped_receiver_is_not_an_ancestor_either(graph: RecordedGraph) -> None:
    assert "inherited.Base.enqueue" not in _edges(
        graph, "CALLS", "inherited.Child.push"
    )


@pytest.mark.parametrize(
    "caller",
    ["typed.Built.ship", "typed.Annotated.ship", "typed.Parameter.ship"],
)
def test_a_typed_receiver_still_resolves_to_its_class(
    graph: RecordedGraph, caller: str
) -> None:
    calls = _edges(graph, "CALLS", caller)
    assert calls == {"typed.Helper.ship": "exact"}


def test_self_on_its_own_class_stays_exact(graph: RecordedGraph) -> None:
    assert _edges(graph, "CALLS", "typed.Selfish.again") == {
        "typed.Selfish.relay": "exact"
    }


def test_an_untyped_receiver_still_guesses_a_method_the_class_lacks(
    graph: RecordedGraph,
) -> None:
    assert _edges(graph, "CALLS", "elsewhere.Source.pump") == {
        "elsewhere.Sink.drain": "heuristic"
    }
