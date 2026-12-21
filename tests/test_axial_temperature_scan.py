"""Peak widths through the axial cache and the temperature-scan summary."""
import os

import numpy as np
import pandas as pd
import pytest

import axial_spectra as A
import run_axial_temperature_scan as scan

MQ, LAM1 = 9.0, 7.438


def test_peak_fwhm_round_trips_through_the_cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ws = np.array([1000.0, 1100.0, 1200.0])
    BAs = np.array([1 - 1j, 2 - 2j, 1 - 1j])
    peakws, peakBAs = np.array([1100.0, 1190.0]), np.array([2 - 2j, 1 - 1j])
    A.save_data(ws, BAs, peakws, peakBAs, 440.0, 60.0, 0.0, MQ, LAM1, peak_fwhm=[12.5, np.nan])
    A.last_peak_fwhm = np.array([])
    assert A.load_cached_data(60.0, 0.0, MQ, LAM1) is not None
    np.testing.assert_array_equal(A.last_peak_fwhm, [12.5, np.nan])


def test_cache_without_fwhm_column_is_recomputed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    A.save_data(np.array([1000.0]), np.array([1 - 1j]), np.array([1000.0]), np.array([1 - 1j]),
                440.0, 60.0, 0.0, MQ, LAM1)
    _, _, peaks_fn, _ = A._spectral_data_paths(60.0, 0.0, MQ, LAM1)
    pd.read_csv(peaks_fn).drop(columns=['peak_fwhm']).to_csv(peaks_fn, index=False)
    assert A.load_cached_data(60.0, 0.0, MQ, LAM1) is None


def test_save_data_rejects_misaligned_widths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError):
        A.save_data(np.array([1000.0]), np.array([1 - 1j]), np.array([1000.0, 1100.0]),
                    np.array([1 - 1j, 1 - 1j]), 440.0, 60.0, 0.0, MQ, LAM1, peak_fwhm=[1.0])


def test_clean_peaks_keeps_widths_aligned():
    peakws = np.array([2200.0, 1700.0, 1702.0])
    peakBAs = np.array([-3j, -1j, -5j])
    widths = np.array([90.0, 1.0, 2.0])
    w, ba, fw = scan.clean_peaks_data(peakws, peakBAs, omega_threshold=5.0, peak_widths=widths)
    np.testing.assert_array_equal(w, [1702.0, 2200.0])
    np.testing.assert_array_equal(fw, [2.0, 90.0])
    np.testing.assert_array_equal(ba, [-5j, -3j])
    # old two-value interface and empty input
    assert len(scan.clean_peaks_data(peakws, peakBAs)) == 2
    w, ba, fw = scan.clean_peaks_data(np.array([]), np.array([]), peak_widths=np.array([]))
    assert len(w) == len(ba) == len(fw) == 0


def test_peak_plot_shows_every_mode(tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    df = pd.DataFrame({'temperature': [10, 10, 10, 20, 20, 20],
                       'peak_omega_squared_dimensionless': [15.2, 24.9, 28.3, 15.2, 24.8, 27.5]})
    df['peak_omega'] = 440.0*np.sqrt(df['peak_omega_squared_dimensionless'])
    out = scan.plot_peaks_vs_temperature(df, os.path.join(tmp_path, 'peaks.png'))
    assert os.path.exists(out)
    assert plt.gca().get_ylim()[1] > 28.3
    plt.close('all')


def test_main_returns_widths_from_cache(tmp_path, monkeypatch):
    """main(return_fwhm=True) hands the widths back with the peaks, also from the cache."""
    monkeypatch.chdir(tmp_path)
    settings = {'ui': 1e-2, 'uf': 1 - 1e-4, 'wi': 700, 'wf': 2400, 'wcount': 1700, 'branch': 'stable',
                'wresolution': 0.01, 'mq_tolerance': 0.01}
    A.save_data(np.array([1000.0, 1100.0]), np.array([1 - 1j, 2 - 2j]), np.array([1100.0]),
                np.array([2 - 2j]), 440.0, 60.0, 0.0, MQ, LAM1, settings=settings, peak_fwhm=[7.0])
    out = A.main(T_value=60.0, show_plot=False, load_if_exists=True, return_fwhm=True)
    assert A.last_used_cache and len(out) == 7
    np.testing.assert_array_equal(out[6], [7.0])
    assert len(A.main(T_value=60.0, show_plot=False, load_if_exists=True)) == 6
