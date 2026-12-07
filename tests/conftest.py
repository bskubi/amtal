"""Tours (tests taking the `tour` fixture) need the testlens_tour package; TestLens loads it in its own runs anyway.
Without it, the tours are skipped."""
try:
    # (the ignore: optional, and an editable install of it is not visible to pyright)
    import testlens_tour  # noqa: F401  # pyright: ignore[reportMissingImports]
except ImportError:
    pass
else:
    pytest_plugins = ["testlens_tour"]


def pytest_configure(config):
    config.addinivalue_line("markers", "example: an illustrative test, written to show a reader how the code works")
