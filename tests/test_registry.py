from collections.abc import Iterator

import pytest

import crunja
from crunja import registry
from crunja.registry import UnknownBlockError, available, get, register


@pytest.fixture(autouse=True)
def clean_registry() -> Iterator[None]:
    """Give every test an empty registry and restore the previous content after it."""
    saved = {kind: dict(blocks) for kind, blocks in registry._REGISTRY.items()}
    for blocks in registry._REGISTRY.values():
        blocks.clear()
    yield
    for kind, blocks in registry._REGISTRY.items():
        blocks.clear()
        blocks.update(saved[kind])


def test_register_and_get():
    @register("diff", "dummy")
    def f(): ...

    assert get("diff", "dummy") is f and "dummy" in available("diff")


def test_unknown_name_lists_available():
    register("diff", "explicit_o6")(lambda: 1)
    with pytest.raises(UnknownBlockError, match="explicit_o6"):
        get("diff", "explicit_o7")


def test_unknown_kind():
    with pytest.raises(ValueError, match="kind"):
        register("stencil", "x")


def test_duplicate_needs_overwrite():
    register("diff", "d")(lambda: 1)
    with pytest.raises(ValueError, match="already registered"):
        register("diff", "d")(lambda: 2)
    register("diff", "d", overwrite=True)(lambda: 2)
    assert get("diff", "d")() == 2


def test_unknown_name_message_is_plain_text():
    # KeyError would print its message in quotes
    with pytest.raises(UnknownBlockError) as err:
        get("diff", "explicit_o7")
    assert str(err.value) == "no diff block named 'explicit_o7'; available: none"


def test_register_is_exported():
    assert crunja.register is register


def test_available_is_sorted():
    for name in ("b", "c", "a"):
        register("diff", name)(lambda: 1)
    assert available("diff") == ("a", "b", "c")


@pytest.mark.parametrize(
    "lookup",
    [lambda: get("stencil", "x"), lambda: available("stencil")],
    ids=["get", "available"],
)
def test_lookup_of_unknown_kind(lookup):
    with pytest.raises(ValueError, match="kind"):
        lookup()


def test_same_name_in_two_kinds():
    register("diff", "o2")(lambda: "diff")
    register("filter", "o2")(lambda: "filter")
    assert get("diff", "o2")() == "diff" and get("filter", "o2")() == "filter"


@pytest.mark.parametrize("name", [3, "", None])
def test_register_refuses_invalid_names(name):
    with pytest.raises(ValueError, match="non-empty string"):
        register("diff", name)


@pytest.mark.parametrize("name", [["explicit_o6"], 6, None])
def test_get_treats_non_string_name_as_unknown(name):
    register("diff", "explicit_o6")(lambda: 1)
    with pytest.raises(UnknownBlockError, match="available: explicit_o6"):
        get("diff", name)


def test_unknown_block_error_without_message():
    assert str(UnknownBlockError()) == ""
