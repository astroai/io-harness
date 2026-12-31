"""your, a reader for both formats that searches for fast radio bursts use. PSRFITS comes from astropy."""

import logging

import numpy as np
from your import Your
from your.formats.filwriter import make_sigproc_object

from io_harness.arrays import native
from io_harness.pulsar import contract, voltages

logging.disable(logging.WARNING)  # it explains what it does for some files


class Reader(contract.Reader):
    libraries = ("your", "numba", "astropy", "numpy")

    def about(self, path):
        file = self.open(path)
        header, pols = file.your_header, file.nifs if file.format == "fil" else file.npoln
        about = {"shape": [_length(file), pols, header.native_nchans], "bits": int(file.nbits)}
        return about | {"step": float(header.native_tsamp), "frequencies": np.asarray(file.chan_freqs, "f8")}

    def samples(self, path):
        file = self.open(path)
        return _part(file, 0, _length(file))

    def window(self, path, start, n):
        return _part(self.open(path), start, n)

    def scaled(self, path, start, n, weighted):
        return _part(self.open(path), start, n, True, weighted)

    def open(self, path):
        if voltages.is_other(path):
            raise NotImplementedError("only SIGPROC and PSRFITS")
        try:
            file = Your(path)
        except ValueError as error:
            if "does not appear to be PSRFITS" in str(error) or "number of ifs" in str(error):
                raise NotImplementedError(str(error)) from error  # it is for searches, with 1 or 4 polarizations
            raise
        if file.format == "fil" and file.nbits < 8:
            raise NotImplementedError("numbers of less than 8 bits in files of SIGPROC")
        return file

    def windows(self, file, starts, n, scaled):
        return np.stack([_part(file, start, n, scaled) for start in starts])

    def band(self, file, first, last):
        return native(_part(file, 0, _length(file))[:, :, first:last])

    def epoch(self, path, batches, n, scaled):
        file = self.open(path)
        return [self.windows(file, starts, n, scaled) for starts in batches]

    def write(self, path, numbers, bits, about):
        if bits != 8:
            raise NotImplementedError("only 8 bits")
        file = make_sigproc_object(
            rawdatafile=path,
            source_name=about["source_name"],
            nchans=numbers.shape[1],
            foff=about["foff"],
            fch1=about["fch1"],
            tsamp=about["tsamp"],
            tstart=about["tstart"],
            nbits=bits,
        )
        file.write_header(path)
        file.append_spectra(numbers, path)
        return path


def _length(file):
    return int(file.your_header.native_nspectra)


def _part(file, start, n, scaled=False, weighted=False):
    if file.format == "fil":
        found = file.formatclass.get_data(file, start, n, npoln=file.nifs)
        found = found.reshape(n, file.nifs, file.nchans)
        return found.astype("f4") if scaled else native(found)
    size = file.nsamp_per_subint
    first, last = start // size, -(-(start + n) // size)
    how = {"apply_scales": scaled, "apply_offsets": scaled, "apply_weights": weighted, "npoln": file.npoln}
    rows = [file.read_subint(row, **how) for row in range(first, last)]
    start -= first * size
    return native((rows[0] if len(rows) == 1 else np.concatenate(rows))[start : start + n])
