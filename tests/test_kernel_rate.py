import numpy as np
import pytest
from scipy.special import erf
from scipy.stats import norm

import nelpy as nel
import nelpy.plotting as npl


def _inhomogeneous_poisson(rng, duration, peak=35.0):
    """Simulate a Gaussian burst over a 2 Hz baseline by Poisson thinning.

    ``peak`` is the proposal rate in Hz and must bound the target rate, which
    peaks at 27 Hz.
    """

    def rate(t):
        return 2 + 25 * np.exp(-0.5 * ((t - duration / 4) / 0.6) ** 2)

    times = np.sort(rng.uniform(0, duration, rng.poisson(peak * duration)))
    return times[rng.uniform(0, peak, times.size) < rate(times)]


def _exact_cost(spikes_by_interval, width):
    """Evaluate the pairwise Shimazaki-Shinomoto cost within each interval.

    This serves as the reference for the FFT-based bandwidth selector. The
    squared-rate term integrates pairs of kernels, including self-pairs,
    using a Gaussian of width ``sqrt(2) * width`` at each lag. The cross term
    evaluates a single kernel of width ``width`` for each distinct pair.
    """
    cost = 0.0
    for spikes in spikes_by_interval:
        # lags[i, j] = spikes[i] - spikes[j]
        lags = spikes[:, None] - spikes[None, :]
        both = norm.pdf(lags, scale=np.sqrt(2) * width).sum()
        cross = norm.pdf(lags, scale=width).sum() - spikes.size * norm.pdf(
            0, scale=width
        )
        cost += both - 2 * cross
    return cost


@pytest.mark.parametrize(
    "estimate",
    [
        nel.utils.kernel_bandwidth,
        lambda st: nel.utils.kernel_rate(st, ds=0.01, sigma=0.1),
    ],
    ids=["kernel_bandwidth", "kernel_rate"],
)
@pytest.mark.parametrize("with_units", [False, True], ids=["no-units", "no-support"])
def test_rejects_empty_spike_train(estimate, with_units):
    if with_units:
        st = nel.SpikeTrainArray([[], []], support=nel.EpochArray(empty=True), fs=1000)
    else:
        st = nel.SpikeTrainArray(empty=True)

    with pytest.raises(ValueError, match="requires a non-empty spike train"):
        estimate(st)


def test_fully_silent_recording_preserves_units_and_sample_grid():
    support = nel.EpochArray([0, 1])
    st = nel.SpikeTrainArray(
        [[], []], support=support, fs=1000, unit_labels=["first", "second"]
    )

    bandwidths = nel.utils.kernel_bandwidth(st)
    rate = nel.utils.kernel_rate(st, ds=0.5, sigma=bandwidths)

    np.testing.assert_array_equal(bandwidths, [np.nan, np.nan])
    np.testing.assert_array_equal(rate.data, np.zeros((2, 2)))
    np.testing.assert_array_equal(rate.abscissa_vals, [0.25, 0.75])
    np.testing.assert_array_equal(rate.support.data, support.data)
    np.testing.assert_array_equal(rate.labels, st.series_labels)


class TestKernelRate:
    def test_event_array_labels_and_default_plot_units(self):
        import matplotlib.pyplot as plt

        events = nel.EventArray(
            [[0.25], [0.75]],
            support=nel.EpochArray([0, 1]),
            fs=1000,
            series_labels=["start", "stop"],
        )
        rate = nel.utils.kernel_rate(events, ds=0.1, sigma=0.1)

        np.testing.assert_array_equal(rate.labels, events.series_labels)
        fig, ax = plt.subplots()
        try:
            npl.plot(rate, ax=ax)
            assert ax.get_ylabel() == "firing rate (Hz)"
        finally:
            plt.close(fig)

    def test_single_spike_gives_normalized_truncated_gaussian(self):
        st = nel.SpikeTrainArray([0.5], support=nel.EpochArray([0, 1]), fs=1000)

        rate = nel.utils.kernel_rate(st, ds=0.001, sigma=0.05)

        lags = rate.abscissa_vals - 0.5
        expected = np.where(
            np.abs(lags) <= 0.2,
            norm.pdf(lags, scale=0.05) / erf(4 / np.sqrt(2)),
            0,
        )
        np.testing.assert_allclose(rate.data[0], expected, atol=1e-12)
        assert rate.data.sum() * 0.001 == pytest.approx(1)

    @pytest.mark.parametrize("implementation", ["compiled", "python"])
    def test_matches_direct_kernel_sum_per_unit_and_interval(
        self, implementation, monkeypatch
    ):
        if implementation == "python":
            # Run the same numerical check through the source coverage.py can trace.
            kernel = nel.utils._gaussian_kernel_sums
            monkeypatch.setattr(
                nel.utils, "_gaussian_kernel_sums", getattr(kernel, "py_func", kernel)
            )
        rng = np.random.default_rng(0)
        support = nel.EpochArray([[0, 3], [4, 6]])
        spikes = [np.sort(rng.uniform(0, 6, n)) for n in (40, 15, 3)]
        spikes = [s[(s < 3) | (s >= 4)] for s in spikes]
        st = nel.SpikeTrainArray(spikes, support=support, fs=1000)
        sigmas = np.array([0.05, 0.2, 0.1])

        rate = nel.utils.kernel_rate(
            st, ds=0.01, sigma=sigmas, truncate=3, edge_correction=False
        )

        centers = rate.abscissa_vals
        expected = np.zeros((3, centers.size))
        for start, stop in support.data:
            grid = (centers >= start) & (centers < stop)
            for unit, (times, sigma) in enumerate(zip(spikes, sigmas)):
                inside = times[(times >= start) & (times < stop)]
                lags = centers[grid, None] - inside[None, :]
                density = norm.pdf(lags, scale=sigma) * (np.abs(lags) <= 3 * sigma)
                expected[unit, grid] = density.sum(axis=1) / erf(3 / np.sqrt(2))
        np.testing.assert_allclose(rate.data, expected, atol=1e-10)

    def test_edge_correction_keeps_constant_rate_at_support_boundaries(self):
        spikes = np.arange(0.0005, 2, 0.001)
        st = nel.SpikeTrainArray(spikes, support=nel.EpochArray([0, 2]), fs=10000)

        corrected = nel.utils.kernel_rate(st, ds=0.01, sigma=0.05)
        uncorrected = nel.utils.kernel_rate(
            st, ds=0.01, sigma=0.05, edge_correction=False
        )

        np.testing.assert_allclose(corrected.data, 1000, rtol=1e-3)
        assert uncorrected.data[0, 0] < 600
        assert uncorrected.data[0, 100] == pytest.approx(1000, rel=1e-3)

    def test_output_grid_matches_binning_and_is_non_negative(self):
        rng = np.random.default_rng(1)
        st = nel.SpikeTrainArray(
            [_inhomogeneous_poisson(rng, 10), _inhomogeneous_poisson(rng, 10)],
            support=nel.EpochArray([0, 10]),
            fs=1000,
        )

        rate = nel.utils.kernel_rate(st, ds=0.02, sigma=0.1)
        bst = st.bin(ds=0.02)

        np.testing.assert_allclose(rate.abscissa_vals, bst.bin_centers)
        np.testing.assert_array_equal(rate.support.data, bst.support.data)
        assert rate.fs == pytest.approx(50)
        np.testing.assert_array_equal(rate.labels, st.unit_labels)
        assert np.all(rate.data >= 0)

    def test_spikes_do_not_contribute_across_support_gaps(self):
        st = nel.SpikeTrainArray(
            [0.95, 0.97, 0.99], support=nel.EpochArray([[0, 1], [1.05, 2]]), fs=1000
        )

        rate = nel.utils.kernel_rate(st, ds=0.01, sigma=0.2)

        assert np.all(rate.data[0, rate.abscissa_vals > 1.05] == 0)
        assert rate.data[0, rate.abscissa_vals < 1].max() > 0

    @pytest.mark.parametrize("edge_correction", [False, True])
    def test_tail_spike_contributes_on_the_original_epoch(self, edge_correction):
        support = nel.EpochArray([[0, 1.125], [1.25, 1.375], [1.5, 2.5]])
        tail_spike = 1.0625
        ds = sigma = 0.25
        truncate = 3
        st = nel.SpikeTrainArray([tail_spike, 1.3125], support=support, fs=1000)

        rate = nel.utils.kernel_rate(
            st, ds=ds, sigma=sigma, truncate=truncate, edge_correction=edge_correction
        )

        binned = st.bin(ds=ds)
        np.testing.assert_array_equal(rate.abscissa_vals, binned.bin_centers)
        np.testing.assert_array_equal(rate.support.data, [[0, 1], [1.5, 2.5]])
        centers = rate.abscissa_vals[:4]
        lags = centers - tail_spike
        density = np.where(
            np.abs(lags) <= truncate * sigma, norm.pdf(lags, scale=sigma), 0
        )
        if edge_correction:
            lower = np.maximum(-centers / sigma, -truncate)
            upper = np.minimum((1.125 - centers) / sigma, truncate)
            mass = norm.cdf(upper) - norm.cdf(lower)
        else:
            mass = erf(truncate / np.sqrt(2))
        np.testing.assert_allclose(rate.data[0, :4], density / mass)
        np.testing.assert_array_equal(rate.data[0, 4:], np.zeros(4))

    def test_uses_bin_grid_when_epoch_durations_round_below_ds(self):
        support = nel.EpochArray([[0.2, 0.3], [0.4, 0.5]])
        st = nel.SpikeTrainArray([0.25, 0.45], support=support, fs=1000)

        rate = nel.utils.kernel_rate(st, ds=0.1, sigma=0.05)

        np.testing.assert_allclose(rate.abscissa_vals, [0.25, 0.45])
        assert np.all(rate.data > 0)

    @pytest.mark.parametrize("spikes", [[0.3125], [0.3125, 0.125]])
    def test_one_full_bin_preserves_the_sample_and_unit_axes(self, spikes):
        stop, ds, sigma = 0.375, 0.25, 0.125
        labels = [f"unit {i}" for i in range(len(spikes))]
        st = nel.SpikeTrainArray(
            [[spike] for spike in spikes],
            support=nel.EpochArray([0, stop]),
            unit_labels=labels,
            fs=1000,
        )

        rate = nel.utils.kernel_rate(st, ds=ds, sigma=sigma)

        center = ds / 2
        mass = norm.cdf((stop - center) / sigma) - norm.cdf(-center / sigma)
        expected = norm.pdf(center, loc=spikes, scale=sigma) / mass
        np.testing.assert_allclose(rate.data, expected[:, None])
        np.testing.assert_array_equal(rate.abscissa_vals, [center])
        np.testing.assert_array_equal(rate.support.data, [[0, ds]])
        np.testing.assert_array_equal(rate.labels, labels)
        assert rate.fs == 1 / ds

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"ds": 0, "sigma": 0.1}, "ds must be positive"),
            ({"ds": 0.01, "sigma": -0.1}, "sigma must be positive"),
            ({"ds": 0.01, "sigma": np.nan}, "sigma must be positive"),
            ({"ds": 0.01, "sigma": np.inf}, "sigma must be positive"),
            ({"ds": 0.01, "sigma": [0.1, 0.2]}, "one value per unit"),
            ({"ds": 0.01, "sigma": 0.1, "truncate": 0}, "truncate must be positive"),
            ({"ds": 2, "sigma": 0.1}, "longer than every support interval"),
        ],
    )
    def test_rejects_invalid_parameters(self, kwargs, match):
        st = nel.SpikeTrainArray([0.1, 0.5], support=nel.EpochArray([0, 1]), fs=1000)

        with pytest.raises(ValueError, match=match):
            nel.utils.kernel_rate(st, **kwargs)

    def test_rejects_unsupported_input(self):
        asa = nel.AnalogSignalArray([0, 1, 0, 1], fs=10)

        with pytest.raises(NotImplementedError, match="not yet supported"):
            nel.utils.kernel_rate(asa, ds=0.1, sigma=0.1)


class TestKernelBandwidth:
    def test_two_spikes_with_widely_spaced_candidates_skip_fft(self, monkeypatch):
        spikes = np.array([0.1, 0.7])
        st = nel.SpikeTrainArray(spikes, support=nel.EpochArray([0, 1]), fs=1000)
        widths = np.array([1e-6, 1.0])

        def reject_fft(*args, **kwargs):
            pytest.fail("A two-spike interval should use direct pairwise scoring")

        monkeypatch.setattr(np.fft, "rfft", reject_fft)

        bandwidth = nel.utils.kernel_bandwidth(st, candidates=widths)

        exact = [_exact_cost([spikes], width) for width in widths]
        np.testing.assert_array_equal(bandwidth, [widths[np.argmin(exact)]])

    @pytest.mark.parametrize("implementation", ["compiled", "python"])
    def test_oversized_grid_uses_occupied_bins(self, implementation, monkeypatch):
        # These spikes fall exactly on the histogram grids. Repeated
        # timestamps exercise the distinction between self-pairs and pairs
        # of different spikes in the same bin.
        spikes = np.repeat(np.arange(80) / 64, 2)
        support = nel.EpochArray([0, 2])
        st = nel.SpikeTrainArray(spikes, support=support, fs=1000)
        widths = np.array([1e-6, 5 / 256, 5 / 128, 5 / 64])

        def reject_fft(*args, **kwargs):
            pytest.fail("The fine histogram exceeds the FFT size limit")

        monkeypatch.setattr(np.fft, "rfft", reject_fft)
        if implementation == "python":
            pair_sum = nel.utils._weighted_histogram_pairs
            monkeypatch.setattr(
                nel.utils,
                "_weighted_histogram_pairs",
                getattr(pair_sum, "py_func", pair_sum),
            )

        scores = nel.utils._bandwidth_cost(
            [spikes], support.data, widths, widths[0] / 5
        )
        expected = [_exact_cost([spikes], width) for width in widths]

        np.testing.assert_allclose(scores, expected, rtol=1e-12)
        np.testing.assert_array_equal(
            nel.utils.kernel_bandwidth(st, candidates=widths),
            [widths[np.argmin(expected)]],
        )

    @pytest.mark.parametrize("n_bins", [483, 512], ids=["odd-fft", "even-fft"])
    def test_bounded_fft_matches_exact_cost_for_gridded_spikes(self, n_bins):
        spikes = np.repeat(np.arange(80) / 64, 2)
        bin_width = 1 / 256
        widths = np.array([5, 10, 20]) * bin_width
        intervals = np.array([[0, n_bins * bin_width]])

        scores = nel.utils._bandwidth_cost([spikes], intervals, widths, bin_width)

        expected = [_exact_cost([spikes], width) for width in widths]
        np.testing.assert_allclose(scores, expected, rtol=1e-12)

    def test_matches_exact_pairwise_cost_within_each_interval(self):
        rng = np.random.default_rng(2)
        support = nel.EpochArray([[0, 20], [21, 24], [25, 40]])
        units = []
        for _ in range(2):
            first = _inhomogeneous_poisson(rng, 20)
            second = 25 + _inhomogeneous_poisson(rng, 15)
            units.append(np.r_[first, second])
        st = nel.SpikeTrainArray(units, support=support, fs=1000)
        candidates = np.geomspace(0.05, 5, 40)

        bandwidths = nel.utils.kernel_bandwidth(st, candidates=candidates)

        for unit, times in enumerate(units):
            by_interval = [times[times < 20], times[times >= 25]]
            exact = [_exact_cost(by_interval, width) for width in candidates]
            assert bandwidths[unit] == candidates[np.argmin(exact)]

    def test_modulated_rate_gets_narrower_bandwidth_than_constant_rate(self):
        rng = np.random.default_rng(3)
        constant = np.sort(rng.uniform(0, 40, 400))
        modulated = _inhomogeneous_poisson(rng, 40)
        st = nel.SpikeTrainArray(
            [constant, modulated], support=nel.EpochArray([0, 40]), fs=1000
        )

        constant_width, modulated_width = nel.utils.kernel_bandwidth(st)

        assert modulated_width < 1
        assert constant_width > 3 * modulated_width

    def test_returns_nan_for_units_with_fewer_than_two_spikes(self):
        st = nel.SpikeTrainArray(
            [[0.1, 0.2, 0.6, 0.65, 0.7], [0.3], []],
            support=nel.EpochArray([0, 1]),
            fs=1000,
        )

        bandwidths = nel.utils.kernel_bandwidth(st)

        assert bandwidths.shape == (3,)
        assert np.isfinite(bandwidths[0])
        assert np.isnan(bandwidths[1:]).all()

    @pytest.mark.parametrize("add_active_unit", [False, True])
    def test_selected_bandwidths_work_with_sparse_units(self, add_active_unit):
        spikes = [[0.3], []]
        if add_active_unit:
            spikes.append([0.1, 0.2, 0.6, 0.65, 0.7])
        st = nel.SpikeTrainArray(spikes, support=nel.EpochArray([0, 1]), fs=1000)
        ds = 0.01
        bandwidths = nel.utils.kernel_bandwidth(st)
        expected_widths = np.where(np.isnan(bandwidths), ds, bandwidths)

        rate = nel.utils.kernel_rate(st, ds=ds, sigma=bandwidths)
        explicit = nel.utils.kernel_rate(st, ds=ds, sigma=expected_widths)

        np.testing.assert_allclose(rate.data, explicit.data)
        assert np.isfinite(rate.data).all()
        assert rate.data[0].max() > 0
        np.testing.assert_array_equal(rate.data[1], np.zeros(rate.data.shape[1]))
        assert np.isnan(bandwidths[:2]).all()

    @pytest.mark.parametrize(
        ("candidates", "match"),
        [([], "non-empty"), ([0.1, np.nan], "finite"), ([0, 0.1], "positive")],
    )
    def test_rejects_invalid_candidates(self, candidates, match):
        st = nel.SpikeTrainArray([0.1, 0.5], support=nel.EpochArray([0, 1]), fs=1000)

        with pytest.raises(ValueError, match=match):
            nel.utils.kernel_bandwidth(st, candidates=candidates)

    def test_rejects_unsupported_input(self):
        with pytest.raises(NotImplementedError, match="not yet supported"):
            nel.utils.kernel_bandwidth(nel.AnalogSignalArray([0, 1, 0], fs=10))
