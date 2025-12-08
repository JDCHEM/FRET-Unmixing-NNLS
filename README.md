# FRET Spectral Unmixing (NNLS)

Background-corrected linear unmixing of donor/acceptor fluorescence spectra using non-negative least squares.

## Features
- Robust background subtraction (per-sample or average)
- Automatic reference averaging
- Publication-quality plots
- CSV results export
- Works with .csv and .txt spectra

## Quick start
```bash
git clone https://github.com/YOUR-USERNAME/FRET-Unmixing-NNLS.git
cd FRET-Unmixing-NNLS
python fret_unmixing.py \
  --donor    "path/to/Donor" \
  --acceptor "path/to/Acceptor" \
  --fret     "path/to/FRET_samples" \
  --bkg      "path/to/Background" \
  --out      "MyResults"