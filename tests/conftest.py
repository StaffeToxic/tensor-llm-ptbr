def pytest_configure(config):
    config.addinivalue_line("markers", "slow: requires a real model or a long run")
