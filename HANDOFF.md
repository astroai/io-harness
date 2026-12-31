# Handoff: io-harness

State on 31 December 2026. For whoever goes on with it, a person or an agent. The [README](README.md) says how to use it,
and [AGENTS.md](AGENTS.md) has the rules.

- **What it is.** It asks libraries that read scientific files the same questions about real public files, and compares
  answers bit by bit, and times in turns. The families are `fits`, `hdf5`, `visibilities`, `zarr`, `asdf`, `pulsar` and
  `hats`.
- **State.** All 1,123 answers of the newest torchfits 2.0, torchhdf5 and torchvisibility are right, alone, from threads
  and again and again. After a fork, two questions about torchfits hang, because they ask PyTorch for four threads there.
  They do so with torchfits 1.4.1, too. 2,547 tries with files that were damaged or changed during a read gave no crash, no
  hang and no mixed data.
- **The last race** was on 16 cores of a cluster on 27 December: torchfits 2.0 is 6.2 times as fast as 1.4.1 over 330
  questions, 28 times as fast as fitsio and Astropy, torchhdf5 6 times as fast as h5py, and torchvisibility 7.4 times as fast
  as casacore and 12.4 times as fast as xradio.
- **The four newest families** ask 695 questions: 211 about Zarr, 195 about ASDF, 199 about recordings of pulsars and 90
  about HATS. `main` of torchzarr, torchpulsar and torchhats of 30 December has no wrong answer. That of torchasdf left
  out one of two names for the same array, and the arrays in other files, which its `main` of 31 December has. What each
  library does not offer yet is in the output of `parity`.
- **Many real files.** `io-harness sweep` asks everything about each file in the `more.toml` of a family, without a question
  that somebody wrote. Answers on 31 December, each asked twice, on 4 cores:

  | family | files | build | right | different |
  | --- | ---: | --- | ---: | --- |
  | `hdf5` | 86 | torchhdf5 9a8460d | 3,432 | 49: `read(["one name"])` gives no dictionary, and a dataset with several names comes under another one than in h5py. Reported, and may be on purpose |
  | `asdf` | 138 | torchasdf 1306062 | 2,645 | |
  | `zarr` | 62 | torchzarr 6c8b14d | 1,843 | |
  | `pulsar` | 79 | torchpulsar 6ec1a0f | 1,306 | |
  | `hats` | 30 | torchhats 3dd776e | 577 | |
  | `visibilities` | 27 | torchvisibility b8b0510 | 450 | |

  The first round, on `main` of 30 December, had found twelve faults and slow cases. The faults are repaired, but for the two of
  torchhdf5 above. Still slower than others are small catalogs of `hats` (about twice as slow as pyarrow, 10 to 30 ms), and
  single questions of `zarr` and `asdf`.
- **Voltages with 2 bits.** Breakthrough Listen's files do not say which bits of a byte come first, and blimpy has it wrong.
  It is the lowest: `Satellites-2bit` has GPS at 1575.42 MHz only then. Its band goes down although OBSBW is positive, and
  OBSFREQ lacks the half channel that later files of that recorder have in it.
- **Damaged copies of them.** `io-harness damage FAMILY READER --more` takes the small ones, with the same questions. 400
  tries for each of the six libraries gave no crash, no hang and no large use of memory.

## Open

1. Not asked about yet: fast radio bursts in HDF5 as CHIME writes them (Zenodo 13954067 has one of 786 MB). Catalogs of
   HATS whose pixels are folders (LIneA's `ztf_dr23`), and torchhats' concat, outer joins, joins through an association,
   maps and extensions, for which LSDB has answers. Files of Webb, Icechunk and zip files on servers. Icechunk with chunks
   in other files. HATS has no `varied.py`. PRESTO's `.pfd`, and one VDIF file whose threads have different clocks
   (`VDIF-VLBI`), which torchpulsar does not take.
2. There are no questions about tables on servers that come in parts, which torchfits can do since 29 December.
3. Of the 330 questions about torchfits, 34 are short of twice as fast without the machine being the limit: 14 wait for
   pandas, Astropy, Arrow or Parquet, 7 for a server, and the rest for the system.
4. Times have not been measured again since 27 December. Only answers have.
