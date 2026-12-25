"""Where damage hurts a FITS file: in its headers, and in the numbers that say where compressed tiles are."""

import re

BLOCK = 2880


def places(content):
    found = []
    for start in re.finditer(rb"(?:SIMPLE  =|XTENSION=)", content):
        end = content.find(b"END" + b" " * 77, start.start())
        if start.start() % BLOCK == 0 and end > 0:
            data = -(-(end + 80) // BLOCK) * BLOCK
            found += [(start.start(), end), (start.start(), end), (data, data + 4096)]
    return found
