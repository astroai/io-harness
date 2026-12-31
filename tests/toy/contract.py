from io_harness import reader


class Reader(reader.Reader):
    def numbers(self, path):
        """All numbers of a file, as an array."""
        raise NotImplementedError

    def open(self, path):
        """Something to give to `part`."""
        raise NotImplementedError

    def part(self, opened, start, stop):
        """Some numbers of an open file."""
        raise NotImplementedError

    def write(self, path, numbers):
        """Write a file and return its path."""
        raise NotImplementedError

    def rewrite(self, path, new):
        """Write a file with the same numbers, beside the path `new`, and return where it is."""
        raise NotImplementedError
