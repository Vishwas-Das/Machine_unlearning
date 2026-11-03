import pytest

from unlearnbench.config import config_from_dict, load_config

BASE = {"name": "t", "split_seed": 0, "model_seeds": [0, 1]}


def test_defaults_and_hash_stable():
    a = config_from_dict(BASE)
    b = config_from_dict(dict(BASE))
    assert a == b
    assert a.hash() == b.hash()
    assert a.model_seeds == (0, 1)


def test_hash_changes_with_content():
    a = config_from_dict(BASE)
    b = config_from_dict({**BASE, "split_seed": 1})
    assert a.hash() != b.hash()


@pytest.mark.parametrize(
    "raw",
    [
        {**BASE, "typo": 1},
        {**BASE, "data": {"forget_fractoin": 0.1}},
        {**BASE, "data": {"forget_mode": "class"}},  # missing forget_class
        {**BASE, "data": {"forget_fraction": 1.5}},
        {**BASE, "model": {"kind": "svm"}},
        {**BASE, "model": {"params": {"random_state": 3}}},
        {**BASE, "model_seeds": []},
        {**BASE, "model_seeds": [1, 1]},
        {**BASE, "name": "has space"},
        {**BASE, "model_seeds": [1.7]},
        {**BASE, "model_seeds": [True]},
        {**BASE, "split_seed": "0"},
        {**BASE, "data": {"forget_mode": "class", "forget_class": 2.5}},
        {**BASE, "data": {"forget_mode": "random", "forget_class": 3}},
    ],
)
def test_invalid_configs_rejected(raw):
    with pytest.raises(ValueError):
        config_from_dict(raw)


def test_example_configs_load():
    from pathlib import Path

    for path in sorted(Path(__file__).parents[1].joinpath("configs").glob("*.yaml")):
        load_config(path)
