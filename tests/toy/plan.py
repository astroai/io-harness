import numpy as np


def questions(path, chance):
    yield {"title": "all numbers", "ask": "numbers"}
    start = chance.randrange(len(np.load(path)) - 10)
    yield {"title": "a part", "ask": "part", "given": {"start": start, "stop": start + 10}, "opened": ["open", {}]}
    yield {"title": "another file with them", "ask": "rewrite", "look": ["look", {"first": 5}]}
