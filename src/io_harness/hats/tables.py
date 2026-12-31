"""Tables as dictionaries of arrays, in an order in which they can be compared."""

from typing import NamedTuple

import numpy as np

from io_harness.answers import Parts


class Lists(NamedTuple):
    """A column with a list of numbers in each row: all of them in one array, and how many each row has."""

    values: np.ndarray
    lengths: np.ndarray


def in_order(columns, all_of_it=False):
    """The rows in the order of the first column, whose numbers are all different, or in that of all columns."""
    keys = [np.asarray(column) for column in (columns.values() if all_of_it else [next(iter(columns.values()))])]
    order = np.lexsort(keys[::-1])
    return {name: _taken(column, order) for name, column in columns.items()}


def _taken(column, order):
    if isinstance(column, Lists):
        values, lengths = map(np.asarray, column)
        starts = np.cumsum(lengths) - lengths
        lengths = lengths[order].astype("i8")
        first = np.repeat(starts[order] - (np.cumsum(lengths) - lengths), lengths)
        return Parts(lengths=lengths, values=values[first + np.arange(len(first))])
    if isinstance(column, list):
        return [column[i] for i in order]
    return np.asarray(column)[order]


def together(tables):
    """One table of several with the same columns."""

    def joined(columns):
        if isinstance(columns[0], Lists):
            return Lists(*(np.concatenate(list(map(np.asarray, parts))) for parts in zip(*columns, strict=True)))
        if isinstance(columns[0], list):
            return [text for column in columns for text in column]
        return np.concatenate(list(map(np.asarray, columns)))

    return {name: joined([table[name] for table in tables]) for name in tables[0]}
