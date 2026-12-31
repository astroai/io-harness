"""asdf, which unpacks all of an array for every part of it. No other library reads the format as a whole."""

from io_harness import server
from io_harness.asdf.readers.asdf import Reader as Asdf


class Reader(Asdf):
    def _opened(self, path, is_mapped=False):
        return super()._opened(path)

    def distant(self, url, ask, given):
        return super().distant(server.local(url), ask, given)
