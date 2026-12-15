from importlib.metadata import version


def test_import():
    import tnllm

    assert tnllm.__name__ == "tnllm"
    assert version("tnllm") == "0.1.0"
