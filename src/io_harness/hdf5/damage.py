"""Where damage hurts an HDF5 file: in what describes groups, types, spaces and chunks."""

import re

SIGNATURES = (
    b"TREE|HEAP|SNOD|OHDR|OCHK|FRHP|FHDB|FHIB|FSHD|FSSE|BTHD|BTIN|BTLF|GCOL|FAHD|FADB|EAHD|EAIB|EASB|EADB|SMTB|SMLI"
)


def places(content):
    found = [(0, 96), (96, 2048)]
    return found + [(one.start(), one.start() + 544) for one in re.finditer(SIGNATURES, content)][:2000]
