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
  about HATS. `main` of torchzarr, torchpulsar and torchhats of 30 December has no wrong answer. That of torchasdf leaves
  out one of two names for the same array, and the arrays in other files. What each library does not offer yet is in the
  output of `parity`.
- **Many real files.** `io-harness sweep` asks everything about each file in the `more.toml` of a family, without a question
  that somebody wrote. On 31 December it asked `main` of torchhdf5 about 58 files and that of torchasdf about 70.
  torchhdf5 had no fault. torchasdf refuses one reference file of Webb whose brackets go on without indentation, and takes
  an ordered map (`!!omap`) for a list, and leaves out second names of arrays. Its thread knows.

## Open

1. Not asked about the four new formats yet: ASDF inside of FITS, as the files of JWST have it. Files of fast radio
   bursts in HDF5, as blimpy and CHIME write them. Stores of Zarr in one zip file, and Icechunk. Catalogs of HATS whose
   pixels are folders, and joins of two catalogs that somebody has made before. HATS has no `varied.py`.
2. There are no questions about tables on servers that come in parts, which torchfits can do since 29 December.
3. Of the 330 questions about torchfits, 34 are short of twice as fast without the machine being the limit: 14 wait for
   pandas, Astropy, Arrow or Parquet, 7 for a server, and the rest for the system.
4. Times have not been measured again since 27 December. Only answers have.
