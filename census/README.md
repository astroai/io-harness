# Which codecs and layouts archives really use

**Rice is the only codec that matters at CADC, but most files have no codec at all.** Of the 2,317 TB of public science
files, 10% are Rice tiles, 70% are uncompressed images, 8% are tables and 11% are not FITS. Rice needs less than a byte
per pixel, so its tenth of the bytes holds 38% of all pixels. HCOMPRESS and GZIP tiles never came up in 1,512 files, and
PLIO only in small masks. Pan-STARRS, the Legacy Survey, DES, ZTF and several ESO surveys use Rice as well, with other
codecs for their masks, while HST, JWST and Euclid use none. So Rice is the first codec that has to be quick. But the
plain image, which needs byte swapping and scaling, matters more than any second codec.

![Share of stored bytes by layout in each collection](census.svg)

Counted on 24 December 2026 on CADC's TAP service, with 144 queries for the totals and 60 that listed files. Headers of
1,512 files were read, 9,674 HDUs in 322 MB. Ranges in brackets are 95% confidence ranges.

## CADC's public science files

| Layout | % of files | % of bytes | % of pixels |
| --- | ---: | ---: | ---: |
| Rice tiles | 4.0 | 10 (10 to 11) | 38 (37 to 39) |
| PLIO tiles | < 0.1 | < 0.1 | < 0.1 |
| Image, not compressed | 62 (60 to 64) | 70 (68 to 73) | 62 (61 to 63) |
| Table | 6.7 (4.5 to 8.9) | 7.7 (5.5 to 9.9) | < 0.1 |
| Not FITS | 27 (26 to 27) | 11 (11 to 12) | < 0.1 |
| Not looked at | 0.2 | 0.1 | < 0.1 |

TESS is a third of the bytes. CADC lists these files and sends readers on to STScI. Without TESS, Rice holds 16% of
1,507 TB and 48% of the pixels. Calibration files, weights and noise maps add 623 TB and look alike: 13% Rice, 79%
uncompressed images.

| Collection | TB | Million files | Draws | % of bytes | Usual tile | Decoded per wanted |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| TESS | 810 (806 to 814) | 28 (28 to 29) | 231 | Image, not compressed 79 (73 to 85)<br>Table 21 (15 to 27) |  |  |
| CFHT | 410 (398 to 421) | 3.2 (3.1 to 3.2) | 233 | Rice tiles 57 (56 to 59)<br>Image, not compressed 41 (39 to 42)<br>Table 1.7 (0.6 to 3.0)<br>Not FITS 0.7 (0.1 to 1.5) | 2112 x 1 | 33 |
| HST | 406 (400 to 413) | 6.7 (6.7 to 6.8) | 163 | Image, not compressed 100 |  |  |
| JCMT | 341 (330 to 352) | 16 (16 to 17) | 74 | Not FITS 75 (74 to 76)<br>Image, not compressed 25 (24 to 26) |  |  |
| EUCLID.DR1 | 77 (72 to 83) | 0.1 | 74 | Image, not compressed 100 |  |  |
| JWST | 66 (62 to 70) | 0.6 (0.6 to 0.7) | 66 | Image, not compressed 99 (97 to 100)<br>Table 1.4 (0.4 to 2.7) |  |  |
| CFHTMEGAPIPE | 64 (61 to 67) | 0.2 | 65 | Image, not compressed 99 (99 to 100)<br>Not FITS 0.5 (0.5 to 0.6) |  |  |
| HSTHLA | 55 (53 to 58) | 1.0 | 61 | Image, not compressed 100 |  |  |
| GEMINI | 35 (34 to 36) | 1.6 | 48 | Image, not compressed 99<br>Not FITS 1.0 (0.8 to 1.1) |  |  |
| SUBARUCADC | 13 (12 to 13) | 0.1 | 39 | Image, not compressed 77 (74 to 79)<br>Rice tiles 23 (21 to 26) | 2048 x 1 | 32 |
| OMM | 12 (12 to 13) | 0.7 | 29 | Image, not compressed 100 |  |  |
| VLASS | 12 (11 to 13) | 0.2 | 28 | Image, not compressed 100 |  |  |
| MACHO | 4.7 (4.3 to 5.1) | 0.2 (0.2 to 0.3) | 18 | Rice tiles 100 | 1124 x 1 | 18 |

"Not FITS" means Starlink `.sdf` files at JCMT, a third of them gzipped as a whole. Collections below 0.1% are left out.

## What a cutout costs

*Decoded per wanted* is the number of pixels a reader decodes for each pixel of a random 64 x 64 cutout when it decodes
whole tiles. A cell index brings it to about 3 for long rows. At CADC that helps one collection most: CFHT, with 276
trillion Rice pixels in 234 TB. Elsewhere the gain can be far larger:

| Where | Tile | Decoded per wanted |
| --- | --- | ---: |
| ZTF raw and difference images | the whole image, 3072 x 3080 | 2,310 |
| DES DR2 | one row of 10,000 | 156 |
| Pan-STARRS | one row of 6,240 | 98 |
| CFHT, most of the Rice pixels at CADC | one row of 2,112 | 33 |
| VISTA and VST at ESO, Subaru at CADC | one row of about 2,100 | 32 to 34 |
| Legacy Survey DR10 | 100 x 100 | 6 |

| Codec | Values | Tile | Absent | Descriptor | Other columns | Files | % of tiled pixels | Collections |
| --- | --- | --- | --- | --- | --- | ---: | ---: | --- |
| RICE_1 | int16 | one row |  | P |  | 137 | 70.0 | CFHT MACHO SUBARUCADC |
| RICE_1 | int16 | one row | BYTEPIX | P |  | 31 | 18.8 | CFHT |
| RICE_1 | float32, zquantiz absent | 25 x 25 | BYTEPIX | P | UNCOMPRESSED_DATA | 17 | 5.8 | CFHTMEGAPIPE SUBARUCADC |
| RICE_1 | float32, subtractive dither 1 | one row |  | P |  | 19 | 3.4 | CFHT SUBARUCADC |
| RICE_1 | float32, zquantiz absent | one row | BYTEPIX | P | UNCOMPRESSED_DATA | 3 | 1.7 | CFHT |
| RICE_1 | float32, subtractive dither 1 | one row |  | P | UNCOMPRESSED_DATA | 1 | 0.4 | CFHT |
| PLIO_1 | int32 | one row |  | P |  | 4 | 0.0 | GEMINICADC |

These are all tiled images in the sample, with their share of the tiled pixels, in science and calibration files alike.

| Values, not compressed | Scaled by | % of their pixels |
| --- | --- | ---: |
| float32 |  | 58.7 |
| int16 | BZERO | 21.7 |
| int32 |  | 15.6 |
| int16 |  | 3.1 |
| int32 | BZERO | 0.4 |
| float64 |  | 0.4 |
| uint8 |  | 0.2 |
| float32 | BLANK | 0.0 |

## Other archives

A few files each, picked by hand. They show what exists, not how much of it there is.

| File | What it holds | Decoded per wanted |
| --- | --- | ---: |
| [Pan-STARRS stack](https://ps1images.stsci.edu/rings.v3.skycell/1360/059/rings.v3.skycell.1360.059.stk.r.unconv.fits) | RICE_1, int16, tiles 6240 x 1 | 98 |
| [Pan-STARRS stack weight](https://ps1images.stsci.edu/rings.v3.skycell/1360/059/rings.v3.skycell.1360.059.stk.r.unconv.wt.fits) | RICE_1, int16, tiles 6240 x 1 | 98 |
| [Pan-STARRS stack mask](https://ps1images.stsci.edu/rings.v3.skycell/1360/059/rings.v3.skycell.1360.059.stk.r.unconv.mask.fits) | GZIP_1, int16, tiles 6240 x 1 | 98 |
| [Pan-STARRS warp](https://ps1images.stsci.edu/rings.v3.skycell/1360/059/rings.v3.skycell.1360.059.wrp.r.55191_53391.fits) | RICE_1, int16, tiles 6240 x 1 | 98 |
| [HST ACS raw](https://stpubdata.s3.us-east-1.amazonaws.com/hst/public/j8pu/j8pu42ecq/j8pu42ecq_raw.fits) | not compressed, int16 |  |
| [HST ACS calibrated](https://stpubdata.s3.us-east-1.amazonaws.com/hst/public/j8pu/j8pu42ecq/j8pu42ecq_flc.fits) | not compressed, float32; not compressed, int16; not compressed, uint8 |  |
| [JWST NIRCam raw](https://stpubdata.s3.us-east-1.amazonaws.com/jwst/public/jw02733/jw02733001001/jw02733001001_02101_00001_nrcb1_uncal.fits) | not compressed, int16 |  |
| [JWST NIRCam calibrated](https://stpubdata.s3.us-east-1.amazonaws.com/jwst/public/jw02733/jw02733001001/jw02733001001_02101_00001_nrcb1_cal.fits) | not compressed, float32; not compressed, int32 |  |
| [Legacy Survey DR10 image](https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr10/south/coadd/000/0001m002/legacysurvey-0001m002-image-r.fits.fz) | RICE_ONE, float32, subtractive dither 2, tiles 100 x 100 | 6 |
| [Legacy Survey DR10 weight](https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr10/south/coadd/000/0001m002/legacysurvey-0001m002-invvar-r.fits.fz) | RICE_1, float32, no dither, tiles 100 x 100 | 6 |
| [Legacy Survey DR10 mask](https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr10/south/coadd/000/0001m002/legacysurvey-0001m002-maskbits.fits.fz) | HCOMPRESS_1, int32, tiles 100 x 100; HCOMPRESS_1, uint8, tiles 100 x 100 | 6 |
| [Legacy Survey DR10 exposures](https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr10/south/coadd/000/0001m002/legacysurvey-0001m002-nexp-r.fits.fz) | HCOMPRESS_1, int16, tiles 100 x 100 | 6 |
| [Legacy Survey DR10 WISE image](https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr10/south/coadd/000/0001m002/legacysurvey-0001m002-image-W1.fits.fz) | RICE_ONE, float32, subtractive dither 2, tiles 100 x 100 | 6 |
| [DES DR2 coadd](https://desdr-server.ncsa.illinois.edu/despublic/dr2_tiles/DES0000-0207/DES0000-0207_r4907p01_r.fits.fz) | RICE_ONE, float32, subtractive dither 2, tiles 10000 x 1; PLIO_1, int32, tiles 10000 x 1 | 156 |
| [DES DR2 detection image](https://desdr-server.ncsa.illinois.edu/despublic/dr2_tiles/DES0000-0207/DES0000-0207_r4907p01_det.fits.fz) | RICE_ONE, float32, subtractive dither 2, tiles 10000 x 1; PLIO_1, int32, tiles 10000 x 1 | 156 |
| [SDSS frame](https://data.sdss.org/sas/dr17/eboss/photoObj/frames/301/3712/3/frame-r-003712-3-0100.fits.bz2) | whole file in bzip2: not compressed, float32 |  |
| [SDSS spectrum](https://data.sdss.org/sas/dr17/eboss/spectro/redux/v5_13_2/spectra/lite/4055/spec-4055-55359-0596.fits) | table |  |
| [ZTF raw](https://irsa.ipac.caltech.edu/ibe/data/ztf/products/raw/2018/0714/212465/ztf_20180714212465_000681_zr_c01_o.fits.fz) | RICE_1, float32, subtractive dither 1, tiles 3072 x 3080 | 2,310 |
| [ZTF science image](https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/2018/0714/212465/ztf_20180714212465_000681_zr_c01_o_q1_sciimg.fits) | not compressed, float32 |  |
| [ZTF science mask](https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/2018/0714/212465/ztf_20180714212465_000681_zr_c01_o_q1_mskimg.fits) | not compressed, int16 |  |
| [ZTF difference image](https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/2018/0714/212465/ztf_20180714212465_000681_zr_c01_o_q1_scimrefdiffimg.fits.fz) | RICE_1, float32, subtractive dither 1, tiles 3072 x 3080 | 2,310 |
| [ZTF reference image](https://irsa.ipac.caltech.edu/ibe/data/ztf/products/ref/000/field000679/zr/ccd15/q1/ztf_000679_zr_c15_q1_refimg.fits) | not compressed, float32 |  |
| [Euclid Q1 NISP raw](https://nasa-irsa-euclid-q1.s3.us-east-1.amazonaws.com/q1/RAW/2681/EUC_LE1_NISP-02681-1-D_20240717T160629.000000Z_01_01_01.00.fits) | not compressed, int16; not compressed, uint8 |  |
| [Euclid Q1 VIS exposure](https://nasa-irsa-euclid-q1.s3.us-east-1.amazonaws.com/q1/VIS/2681/EUC_VIS_SWL-DET-002681-00-1-0000000__20241017T042839.727728Z.fits) | not compressed, float32; not compressed, int32 |  |
| [Euclid Q1 VIS mosaic](https://nasa-irsa-euclid-q1.s3.us-east-1.amazonaws.com/q1/MER/102018211/VIS/EUC_MER_BGSUB-MOSAIC-VIS_TILE102018211-ACBD03_20241018T142710.276838Z_00.00.fits) | not compressed, float32 |  |
| [ESO OmegaCAM raw](https://dataportal.eso.org/dataPortal/file/OMEGA.2011-04-05T08:27:45.557) | whole file in .Z: not compressed, int16 |  |
| [ESO VST ATLAS image](https://dataportal.eso.org/dataPortal/file/ADP.2013-10-15T15:59:51.190) | RICE_1, int32, tiles 2159 x 1 | 34 |
| [ESO KiDS image](https://dataportal.eso.org/dataPortal/file/ADP.2015-02-05T12:41:23.050) | not compressed, float32 |  |
| [ESO VPHAS+ image](https://dataportal.eso.org/dataPortal/file/ADP.2013-08-19T15:03:41.750) | RICE_1, int32, tiles 2048 x 1 | 32 |
| [ESO VHS image](https://dataportal.eso.org/dataPortal/file/ADP.2011-10-01T03:32:02.140) | RICE_1, int32, tiles 2107 x 1; RICE_1, int32, tiles 2106 x 1; RICE_1, int32, tiles 2108 x 1 | 33 |
| [ESO HAWK-I image](https://dataportal.eso.org/dataPortal/file/ADP.2016-07-18T09:00:02.473) | not compressed, float32 |  |
| [ESO MUSE cube](https://dataportal.eso.org/dataPortal/file/ADP.2016-06-01T14:07:30.134) | not compressed, float32 |  |
| [NOIRLab](https://astroarchive.noirlab.edu/api/) | not read (ConnectionError) |  |
| [Rubin stamp of 3I/ATLAS](https://zenodo.org/records/19244429/files/Rubin_3I_ATLAS_Chandler%2B26.tar) | not compressed, float32; not compressed, int32; table |  |

- **NOIRLab** reset every connection from this machine, so no header was read. CADC lists 13 million of its files, and
  11 million of them end in `.fz`.
- **Rubin** releases its images only to people with data rights. The stamps of 3I/ATLAS on Zenodo are public cutouts and
  say nothing about the native files.

## What it means for torchfits

1. **Rice comes first, above all 16-bit integers in tiles of one row.** They make up 89% of the tiled pixels at CADC.
   Dithered floats come next, because the Legacy Survey, DES and ZTF use them.
2. **Images without a codec matter as much.** They hold more pixels than Rice at CADC, and everything read from HST,
   JWST and Euclid. The work is planning the reads and swapping bytes. Float32 and unsigned 16-bit integers cover 80% of
   it.
3. **HCOMPRESS, PLIO and GZIP are for masks.** Those of the Legacy Survey use HCOMPRESS, in its lossless form, DES uses
   PLIO, and Pan-STARRS uses GZIP. All three hold few bytes, but a training sample with masks needs them every time.
4. **An index pays most for ZTF.** A reader that decodes whole tiles decodes 9.5 million pixels for one cutout.

A reader must survive these, and each was seen in a real file:

- **`BYTEPIX` is absent** for 26% of the tiled pixels at CADC, also in 16-bit images. The default is 4.
- **Rice has two names.** The Legacy Survey and DES write `RICE_ONE`.
- **The ending does not tell the codec.** Reduced Gemini files hold PLIO masks and end in `.fits`.
- **Floats without `ZQUANTIZ`**, and an `UNCOMPRESSED_DATA` column for tiles that could not be rounded.
- **Several codecs in one file**, over 120 HDUs in one file, and stray bytes after the last HDU.
- **Files compressed as a whole:** `.sdf.gz` at JCMT, `.fits.bz2` at SDSS and `.fits.Z` for OmegaCAM raw data at ESO.
- **Servers without ranges.** IRSA sends the whole ZTF file for any range. ESO does so for some products and calls it
  error 416. CADC redirects twice, and the last address carries an access grant.

Every descriptor was of type P. Type Q did not come up.

## How it was done

- **Totals.** A sum over one collection of 1.7 million products (DAO) did not finish in 14 minutes, so the count is a
  sample too. Identifiers of files are random numbers with an index. The script counts 144 random ranges of them on the
  server, about 3 million files, and scales up. This agrees with the counts that CADC keeps in `caom2.EnumField`, for
  collections with one science file per product: SDSS 9,293,888 against 9,288,771, MACHO 237,408 against 237,116, VLASS
  186,898 against 188,638.
- **Sample.** 1,577 draws from a list of 480,000 FITS files, per collection, role and ending. Half of the chance is
  equal for all files and half goes with size. Every draw is weighted with the inverse of its chance.
- **Ranges.** 2,000 bootstrap replicas draw the identifier ranges and the files again. In a simulation such ranges held
  the truth in 86 to 98% of the cases, the lower value for 10 draws. They cannot show what no draw found: any such
  layout holds less than 0.9% of the science bytes, with 95% confidence.
- **Check.** For 24 whole files, one per stratum, HDU sizes, codecs and tiles agree with astropy.

**What this cannot tell:** how often files are read, since no access statistics are public. What is inside `.sdf`, tar
and HDF5 files. What APASS uses (2 TB, refused with HTTP 400). Files that CADC lists without a size, from NOIRLab, SDSS,
Subaru, XMM-Newton and Chandra, are not in the totals.

`python census.py count`, then `draw`, `headers`, `others` and `report`. Only `report` works offline, from the files in
this folder, and it prints every table on this page but the short one under *What a cutout costs*. The program needs NumPy
and requests.
