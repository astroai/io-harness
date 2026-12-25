from io_harness.question import Question


def questions():
    yield Question("all", "reads", "numbers", lambda draw: {"path": draw.file("few")}, files=("few",))
    yield Question("all, cold", "reads", "numbers", lambda draw: {"path": draw.copy("few")}, files=("few",), cold=True)

    def place(draw):
        start = draw.random.randrange(900)
        return {"start": start, "stop": start + 100}

    opened = "open", lambda draw: {"path": draw.file("few")}
    yield Question("part", "reads", "part", place, opened=opened, files=("few",), draws=3)
    yield Question(
        "write",
        "writes",
        "write",
        lambda draw: {"path": draw.new("written.npy"), "numbers": draw.arrays("few")},
        files=("few",),
        look=lambda truth, path: truth.numbers(path),
    )
