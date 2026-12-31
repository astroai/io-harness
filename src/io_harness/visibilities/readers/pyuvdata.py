"""pyuvdata, for UVFITS and UVH5. It reads Measurement Sets too, but puts all rows into another order."""

import warnings

import numpy as np
from pyuvdata import UVData

from io_harness.visibilities import contract

NAMES = {1: "I", 2: "Q", 3: "U", 4: "V", -1: "RR", -2: "LL", -3: "RL", -4: "LR", -5: "XX", -6: "YY", -7: "XY", -8: "YX"}
# Without what only checks or changes the content.
PLAIN = {"run_check": False, "run_check_acceptability": False, "fix_old_proj": False}


class Reader(contract.Reader):
    libraries = ("pyuvdata", "numpy", "h5py", "astropy")

    def _data(self, path, **options):
        if not path.endswith((".uvh5", ".uvfits")):
            raise NotImplementedError("only UVFITS and UVH5")
        data = UVData()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data.read(path, **PLAIN, **options)
        return data

    def about(self, path):
        data = self._data(path, read_data=False)
        names = [NAMES[number] for number in data.polarization_array.tolist()]
        parts = [
            {"rows": data.Nblts, "frequencies": data.freq_array[_band(data, i)], "polarizations": names}
            for i in range(data.Nspws)
        ]
        return {"antennas": [name.split("\0")[0].strip() for name in data.telescope.antenna_names], "parts": parts}

    def read(self, path, part, quantities):
        data = self._data(path)
        band = _band(data, part)
        found = {
            "vis": data.data_array[:, band],
            "flags": data.flag_array[:, band],
            "weights": data.nsample_array[:, band],
            "uvw": data.uvw_array,
        }
        return {quantity: found[quantity] for quantity in quantities}

    def channels(self, path, part, start, stop):
        if part:
            data = self._data(path)
            return data.data_array[:, _band(data, part)][:, start:stop]
        return self._data(path, freq_chans=np.arange(start, stop)).data_array

    def finish(self, ask, answer):
        """Its baselines go from the second antenna to the first, and those of CASA from the first to the second."""
        if ask == "channels":
            return answer.conj()
        if ask != "read":
            return answer
        turn = {"vis": np.conj, "uvw": np.negative}
        return {quantity: turn.get(quantity, np.asarray)(array) for quantity, array in answer.items()}


def _band(data, part):
    """Where the channels of a band are, as it puts those of all bands into one array."""
    return slice(None) if data.Nspws == 1 else data.flex_spw_id_array == data.spw_array[part]
