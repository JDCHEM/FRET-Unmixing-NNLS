# -*- coding: utf-8 -*-
"""
Created on Wed Dec  3 11:03:50 2025

@author: Jyothis Devasia
"""

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
FRET Spectral Unmixing using Non-Negative Least Squares (NNLS)
=============================================================

Author: Your Name
Date   2025
License: MIT (feel free to change)

Features
--------
- Automatic background subtraction (per-file or average)
- Robust loading of .csv/.txt spectra
- Donor + Acceptor reference averaging with background correction
- NNLS unmixing (scipy.optimize.nnls)
- Beautiful publication-ready plots
- CSV results table
- Fully configurable via command-line arguments (perfect for GitHub)

Usage example
-------------
python fret_unmixing.py \
  --donor    "data/Donor" \
  --acceptor "data/Acceptor" \
  --fret     "data/FRET" \
  --bkg      "data/Background" \
  --out      "results"
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import nnls
from scipy.interpolate import interp1d
from pathlib import Path
from typing import List
import argparse


# ========================== PLOT STYLE (customize as you like) ==========================
DONOR_REF_COLOR = 'cyan'
ACCEPTOR_REF_COLOR = 'magenta'
REF_FILL_DONOR = 'lightcyan'
REF_FILL_ACCEPTOR = 'lightpink'
FRET_RAW_COLOR = 'black'
DONOR_CONTRIB_LINE_COLOR = 'cyan'
ACCEPTOR_CONTRIB_LINE_COLOR = 'magenta'
FIT_LINE_COLOR = 'green'
DONOR_FILL_COLOR = 'lightcyan'
ACCEPTOR_FILL_COLOR = 'lightpink'
FILL_ALPHA = 0.35
LINEWIDTH = 2.5
FONTSIZE_LABEL = 13
FONTSIZE_TITLE = 15
FONTSIZE_LEGEND = 11
FIGURE_SIZE = (11, 7)


def load_spectrum(filepath: str):
    """Load spectrum from .csv or .txt, very robust."""
    try:
        # Most common format: two columns, possible header/comment lines
        df = pd.read_csv(filepath, header=None, comment='#', delim_whitespace=True, on_bad_lines='skip')
        if df.shape[1] < 2:
            df = pd.read_csv(filepath, header=None, skiprows=1, comment='#')
        return df.iloc[:, 0].values.astype(float), df.iloc[:, 1].values.astype(float)
    except:
        # Fallback
        data = np.loadtxt(filepath, delimiter=None)
        return data[:, 0], data[:, 1]


def main():
    parser = argparse.ArgumentParser(description="FRET spectral unmixing with NNLS")
    parser.add_argument('--donor', required=True, help='Folder with donor-only spectra')
    parser.add_argument('--acceptor', required=True, help='Folder with acceptor-only spectra')
    parser.add_argument('--fret', required=True, help='Folder with FRET sample spectra')
    parser.add_argument('--bkg', required=True, help='Folder with background spectra (same filenames as FRET preferred)')
    parser.add_argument('--out', default='Results', help='Output folder')
    parser.add_argument('--no-show', action='store_true', help='Do not pop up plots (good for server)')
    args = parser.parse_args()

    path_donor = Path(args.donor)
    path_acceptor = Path(args.acceptor)
    path_fret = Path(args.fret)
    path_background = Path(args.bkg)
    path_results = Path(args.out)
    path_results.mkdir(parents=True, exist_ok=True)
    SHOW_PLOTS = not args.no_show
    SAVE_PLOTS = True

    # ========================== Load donor reference (defines master grid) ==========================
    donor_files = list(path_donor.glob('*.csv')) + list(path_donor.glob('*.txt'))
    if not donor_files:
        raise ValueError("No donor files found!")
    wl_master, _ = load_spectrum(str(donor_files[0]))

    # ========================== Average background ==========================
    bkg_files = list(path_background.glob('*.csv')) + list(path_background.glob('*.txt'))
    average_bkg_interp = np.zeros_like(wl_master)
    if bkg_files:
        bkg_list = []
        for f in bkg_files:
            wl_b, intens_b = load_spectrum(str(f))
            interp_b = interp1d(wl_b, intens_b, kind='linear', bounds_error=False, fill_value=0.0)
            bkg_list.append(interp_b(wl_master))
        average_bkg_interp = np.mean(bkg_list, axis=0)

    # ========================== Donor reference (bg-corrected average) ==========================
    donor_corrected_list = []
    for f in donor_files:
        wl, intens = load_spectrum(str(f))
        interp = interp1d(wl, intens, kind='linear', bounds_error=False, fill_value=0.0)
        intens_corr = np.maximum(interp(wl_master) - average_bkg_interp, 0)
        donor_corrected_list.append(intens_corr)
    donor_ref = np.mean(donor_corrected_list, axis=0)

    # ========================== Acceptor reference ==========================
    acceptor_files = list(path_acceptor.glob('*.csv')) + list(path_acceptor.glob('*.txt'))
    acceptor_ref = np.zeros_like(donor_ref)
    if acceptor_files:
        acceptor_corrected_list = []
        for f in acceptor_files:
            wl, intens = load_spectrum(str(f))
            interp = interp1d(wl, intens, kind='linear', bounds_error=False, fill_value=0.0)
            intens_corr = np.maximum(interp(wl_master) - average_bkg_interp, 0)
            acceptor_corrected_list.append(intens_corr)
        acceptor_ref = np.mean(acceptor_corrected_list, axis=0)
    else:
        print("Warning: No acceptor files → acceptor contribution will be zero")

    # Plot references
    plt.figure(figsize=FIGURE_SIZE)
    plt.plot(wl_master, donor_ref, color=DONOR_REF_COLOR, lw=LINEWIDTH, label='Donor ref')
    plt.plot(wl_master, acceptor_ref, color=ACCEPTOR_REF_COLOR, lw=LINEWIDTH, label='Acceptor ref')
    plt.fill_between(wl_master, 0, donor_ref, color=REF_FILL_DONOR, alpha=FILL_ALPHA)
    plt.fill_between(wl_master, 0, acceptor_ref, color=REF_FILL_ACCEPTOR, alpha=FILL_ALPHA)
    plt.xlabel('Wavelength (nm)', fontsize=FONTSIZE_LABEL)
    plt.ylabel('Intensity (a.u.)', fontsize=FONTSIZE_LABEL)
    plt.title('Background-Corrected Reference Spectra', fontsize=FONTSIZE_TITLE)
    plt.legend(fontsize=FONTSIZE_LEGEND)
    plt.tight_layout()
    plt.savefig(path_results / '00_Reference_Spectra.png', dpi=300)
    if SHOW_PLOTS: plt.show()
    plt.close()

    # ========================== Process FRET samples ==========================
    fret_files = sorted(list(path_fret.glob('*.csv')) + list(path_fret.glob('*.txt')))
    results = []

    X = np.column_stack((donor_ref, acceptor_ref))

    for fret_file in fret_files:
        wl_s, raw_s = load_spectrum(str(fret_file))
        interp_s = interp1d(wl_s, raw_s, kind='linear', bounds_error=False, fill_value=0.0)
        sample_interp = interp_s(wl_master)

        # Prefer dedicated background file background if exists
        bkg_file = path_background / fret_file.name
        if bkg_file.exists():
            wl_b, raw_b = load_spectrum(str(bkg_file))
            interp_b = interp1d(wl_b, raw_b, kind='linear', bounds_error=False, fill_value=0.0)
            bkg = interp_b(wl_master)
            print(f"{fret_file.name}: using dedicated background")
        else:
            bkg = average_bkg_interp
            print(f"{fret_file.name}: using average background")

        sample_corrected = np.maximum(sample_interp - bkg, 0)

        coeffs, rnorm = nnls(X, sample_corrected)
        c_D, c_A = coeffs
        recon = c_D * donor_ref + c_A * acceptor_ref
        total = c_D + c_A
        perc_D = c_D / total * 100 if total > 0 else 0
        perc_A = c_A / total * 100 if total > 0 else 0
        E_app = perc_A

        results.append({
            'Filename': fret_file.name,
            'Donor_contrib': round(c_D, 4),
            'Acceptor_contrib': round(c_A, 4),
            'Total_signal': round(total, 4),
            'Donor_%': round(perc_D, 2),
            'Acceptor_%': round(perc_A, 2),
            'E_app_%': round(E_app, 2),
            'Residual_norm': round(rnorm, 5)
        })

        # Plot
        plt.figure(figsize=FIGURE_SIZE)
        plt.plot(wl_master, sample_corrected, color=FRET_RAW_COLOR, lw=LINEWIDTH, label='FRET sample')
        plt.plot(wl_master, c_D * donor_ref, color=DONOR_CONTRIB_LINE_COLOR, lw=LINEWIDTH,
                 label=f'Donor ({perc_D:.1f} %) = {c_D:.3f}')
        plt.plot(wl_master, c_A * acceptor_ref, color=ACCEPTOR_CONTRIB_LINE_COLOR, lw=LINEWIDTH,
                 label=f'Acceptor ({perc_A:.1f} %) = {c_A:.3f}')
        plt.plot(wl_master, recon, color=FIT_LINE_COLOR, lw=LINEWIDTH+0.8, ls='--',
                 label=f'Fit (res = {rnorm:.5f})')
        plt.fill_between(wl_master, 0, c_D * donor_ref, color=DONOR_FILL_COLOR, alpha=FILL_ALPHA)
        plt.fill_between(wl_master, 0, c_A * acceptor_ref, color=ACCEPTOR_FILL_COLOR, alpha=FILL_ALPHA)
        plt.title(f'{fret_file.stem}  —  E_app = {E_app:.1f} %', fontsize=FONTSIZE_TITLE)
        plt.xlabel('Wavelength (nm)', fontsize=FONTSIZE_LABEL)
        plt.ylabel('Intensity (a.u.)', fontsize=FONTSIZE_LABEL)
        plt.legend(fontsize=FONTSIZE_LEGEND)
        plt.tight_layout()
        plt.savefig(path_results / f'{fret_file.stem}_unmixed.png', dpi=300)
        if SHOW_PLOTS: plt.show()
        plt.close()

    # Save results table
    results_df = pd.DataFrame(results)
    results_df.to_csv(path_results / 'FRET_Unmixing_Results.csv', index=False, float_format='%.4f')
    print("\n=== ALL DONE ===")
    print(f"Results saved to: {path_results.resolve()}")


if __name__ == "__main__":
    main()