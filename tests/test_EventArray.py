import numpy as np
import pytest

import nelpy as nel
from nelpy.core._eventarray import _restrict_event_series_to_intervals
from nelpy.utils import ragged_array


def _reference_restrict_events(events, intervals):
    events = np.asarray(events)
    pieces = []
    for start, stop in intervals:
        start_idx = np.searchsorted(events, start)
        stop_idx = np.searchsorted(events, stop)
        pieces.append(events[start_idx:stop_idx])
    if not pieces:
        return np.empty(0, dtype=events.dtype)
    return np.concatenate(pieces)


class TestEventArray:
    def test_copy(self):
        abscissa_vals = np.array([[2, 3, 4, 5], [11, 12, 13, 14]])
        fs = 2
        series_labels = ["a", "b"]
        ea = nel.EventArray(
            abscissa_vals=abscissa_vals, fs=fs, series_labels=series_labels
        )
        copied_ea = ea.copy()

        # Ensure slicers are attached to copied object
        assert hex(id(copied_ea)) == hex(id(copied_ea.loc.obj))
        assert hex(id(copied_ea)) == hex(id(copied_ea.iloc.obj))

        # Verify all attributes are equal
        assert ea._fs == copied_ea._fs
        assert ea._series_ids == copied_ea._series_ids
        assert ea._series_labels == copied_ea._series_labels
        assert ea._series_tags == copied_ea._series_tags
        assert ea._label == copied_ea._label
        # not sure why this didn't work:
        # assert np.all(ea._data == copied_ea._data)
        # is it because it was an object (array of arrays)?
        # But everything works for the assertions below so I think it's ok?
        for series in range(ea.n_series):
            assert np.all(ea.data[series] == copied_ea.data[series])

    def test_flatten(self):
        abscissa_vals = np.array(
            [
                [1, 3, 5],
                [2, 4, 6],
                [0, 7, 8],
            ]
        )
        fs = 10
        series_labels = ["a", "b", "c"]
        ea = nel.EventArray(
            abscissa_vals=abscissa_vals, fs=fs, series_labels=series_labels
        )
        flat = ea.flatten(series_id=42, series_label="all")
        # Should have a single series
        assert flat.n_series == 1
        # All events from all series, sorted
        expected = np.sort(np.concatenate(abscissa_vals))
        np.testing.assert_array_equal(flat.data[0], expected)
        # Series id and label
        assert flat.series_ids == [42]
        assert flat.series_labels == ["all"]
        # Flattening an already single-series EventArray returns equivalent object
        single = nel.EventArray(abscissa_vals=[[1, 2, 3]], fs=fs)
        single_flat = single.flatten()
        assert single_flat.n_series == 1
        np.testing.assert_array_equal(single_flat.data[0], [1, 2, 3])


class TestBinnedEventArray:
    def test_copy(self):
        abscissa_vals = np.array([[2, 3, 4, 5], [11, 12, 13, 14]])
        fs = 2
        series_labels = ["a", "b"]
        ea = nel.EventArray(
            abscissa_vals=abscissa_vals, fs=fs, series_labels=series_labels
        )

        bea = nel.BinnedEventArray(ea, ds=1)
        copied_bea = bea.copy()

        # Ensure slicers are attached to copied object
        assert hex(id(copied_bea)) == hex(id(copied_bea.loc.obj))
        assert hex(id(copied_bea)) == hex(id(copied_bea.iloc.obj))

        # Verify all attributes are equal
        assert bea._fs == copied_bea._fs
        assert bea._series_ids == copied_bea._series_ids
        assert bea._series_labels == copied_bea._series_labels
        assert bea._series_tags == copied_bea._series_tags
        assert bea._label == copied_bea._label
        assert bea._ds == copied_bea._ds
        assert np.all(bea._bins == copied_bea._bins)
        assert np.all(bea._data == copied_bea._data)
        assert np.all(bea._bin_centers == copied_bea._bin_centers)
        assert np.all(bea._binned_support == copied_bea._binned_support)
        assert bea._eventarray == bea._eventarray

    def test_repr_label_summarization(self):
        # Small number of labels: all should be shown
        abscissa_vals = np.array([[1, 2], [3, 4], [5, 6]])
        series_labels = ["a", "b", "c"]
        ea = nel.EventArray(abscissa_vals=abscissa_vals, series_labels=series_labels)
        bea = nel.BinnedEventArray(ea, ds=1)
        r = repr(bea)
        assert "['a', 'b', 'c']" in r
        # Large number of labels: should be summarized
        n = 10
        abscissa_vals = np.array([np.arange(2) + i * 10 for i in range(n)])
        series_labels = [str(i) for i in range(n)]
        ea = nel.EventArray(abscissa_vals=abscissa_vals, series_labels=series_labels)
        bea = nel.BinnedEventArray(ea, ds=1)
        r = repr(bea)
        # Should show first 3 and last 2 labels, with ...
        assert "[0, 1, 2, ..., 8, 9]" in r or "['0', '1', '2', ..., '8', '9']" in r


class TestSpikeTrainArray:
    def test_construct(self):
        fs = 1
        series_ids = [21]
        series_labels = ["pyr"]
        series_tags = ["CA1"]
        label = "hippocampal units"
        series_label = "Neuron$"
        sta = nel.SpikeTrainArray(
            [0, 1.5, 3],
            fs=fs,
            label=label,
            series_ids=series_ids,
            series_labels=series_labels,
            series_label=series_label,
            series_tags=series_tags,
        )

        # Verify STA's attributes are same as arguments
        # passed to the constructor
        assert sta.fs == fs
        assert sta.series_ids == series_ids
        assert sta.series_tags == series_tags
        assert sta.series_labels == series_labels
        assert sta.label == label
        assert sta._series_label == series_label

        # Verify other attributes
        assert sta.n_series == 1

    def test_indexing(self):
        sta = nel.SpikeTrainArray(
            [
                [1, 2, 3, 4, 5, 6, 7, 8, 9.5, 10, 10.5, 11.4, 15, 18, 19, 20, 21],
                [4, 8, 17],
            ],
            support=nel.EpochArray([[0, 8], [12, 22]]),
            fs=1,
        ).bin(ds=1)
        sta._desc = "test case for sta"
        data = sta.data

        sta_indexed = sta[nel.EpochArray([[2, 8], [9, 14], [19.5, 25]]), 1]

        assert sta_indexed.n_series == 1

        # make sure original object's data didn't get mutated when indexing
        assert np.all(sta.data == data)

        # make sure metadata didn't get lost!
        assert sta_indexed._desc == sta._desc

    def test_empty(self):
        sta = nel.SpikeTrainArray(
            [[3, 4, 5, 6, 7], [2, 4, 5]], support=nel.EpochArray([0, 8]), fs=1
        )

        desc = "test case for sta"
        sta._desc = desc
        n_series = sta.n_series

        sta1 = sta.empty(inplace=False)
        sta.empty(inplace=True)

        assert sta.n_series == n_series
        assert sta._desc == desc  # ensure metadata preserved
        assert sta.isempty
        assert sta.support.isempty

        # Emptying should be consistent whether we do it
        # in place or not
        assert sta1.n_series == sta.n_series
        assert sta1._desc == sta._desc
        assert sta1.isempty
        assert sta1.support.isempty

    def test_copy_without_data(self):
        sta = nel.SpikeTrainArray(
            [[3, 4, 5, 6, 7], [2, 4, 5]], support=nel.EpochArray([0, 8]), fs=1
        )

        desc = "test case for sta"
        sta._desc = desc

        sta_copied = sta._copy_without_data()

        assert sta_copied.n_series == sta.n_series
        assert sta_copied._desc == sta._desc
        assert sta_copied.isempty


class TestBinnedSpikeTrainArray:
    def test_bin_uses_half_open_edges(self):
        spikes = nel.SpikeTrainArray(
            [[0, 0.5, 0.5, 1, 2, 2.5, 3], [0.25, 1, 2.75]],
            support=nel.EpochArray([[0, 1.25], [2, 3.25]]),
            fs=1000,
        )

        binned = spikes.bin(ds=0.5)

        np.testing.assert_array_equal(binned.data, [[1, 2, 1, 1], [1, 0, 0, 1]])
        np.testing.assert_array_equal(binned.bins, [0, 0.5, 1, 2, 2.5, 3])

    @pytest.mark.parametrize(
        "start, stop, ds, n_bins",
        [
            (0, 0.3, 0.1, 3),
            (2, 2.3, 0.1, 3),
            (-0.3, 0, 0.1, 3),
            (0.2, 0.3, 0.1, 1),
            (0.3, 15.7, 1.1, 14),
        ],
    )
    def test_bin_keeps_full_decimal_width_bins(self, start, stop, ds, n_bins):
        spikes = nel.SpikeTrainArray(
            start + (np.arange(n_bins) + 0.5) * ds,
            support=nel.EpochArray([start, stop]),
            fs=1000,
        )

        binned = spikes.bin(ds=ds)

        np.testing.assert_array_equal(binned.data, np.ones((1, n_bins), dtype=int))
        np.testing.assert_allclose(binned.bins, np.linspace(start, stop, n_bins + 1))
        assert binned.support.stop <= stop

    def test_bin_drops_genuinely_partial_decimal_width_bin(self):
        spikes = nel.SpikeTrainArray(
            [0.05, 0.15, 0.25], support=nel.EpochArray([0, 0.2999999]), fs=1000
        )

        binned = spikes.bin(ds=0.1)

        np.testing.assert_array_equal(binned.data, [[1, 1]])
        np.testing.assert_allclose(binned.bins, [0, 0.1, 0.2])

    @pytest.mark.parametrize("bounds", [[[0, 0.1], [1, 1.1]], []])
    def test_bin_returns_empty_when_no_full_bins_fit(self, bounds):
        spikes = nel.SpikeTrainArray(
            [[0.05], [1.05]],
            support=nel.EpochArray(bounds),
            series_ids=[12, 34],
            fs=1000,
        )
        original_support = spikes.support.data

        binned = spikes.bin(ds=0.5)

        assert binned.isempty
        assert binned.support.isempty
        assert binned.series_ids == [12, 34]
        assert binned.data.shape == (2, 0)
        assert binned.bins.size == binned.bin_centers.size == 0
        assert binned.binned_support.shape == (0, 2)
        np.testing.assert_array_equal(spikes.support.data, original_support)

    def test_rebin_rounds_float_ratio_and_drops_partial_group(self):
        st = nel.SpikeTrainArray(
            np.arange(0.05, 0.8, 0.1), support=nel.EpochArray([0, 0.8]), fs=1000
        )
        bst = st.bin(ds=0.1)

        rebinned = bst.rebin(w=0.3 / 0.1)  # 2.9999999999999996

        assert rebinned.ds == pytest.approx(0.3)
        np.testing.assert_array_equal(rebinned.data, [[3, 3]])

    @pytest.mark.parametrize("w", [0.125 / 0.05, 0, -1])
    def test_rebin_rejects_w_that_is_not_a_positive_whole_number(self, w):
        st = nel.SpikeTrainArray([0.1, 0.5], support=nel.EpochArray([0, 1]), fs=1000)

        with pytest.raises(ValueError, match="positive whole number"):
            st.bin(ds=0.1).rebin(w=w)

    def test_construct_with_sta(self):
        fs = 1
        series_ids = [21]
        series_labels = ["pyr"]
        series_tags = ["CA1"]
        label = "hippocampal units"
        sta = nel.SpikeTrainArray(
            [0, 1.5, 3],
            fs=fs,
            label=label,
            series_ids=series_ids,
            series_labels=series_labels,
            series_tags=series_tags,
        )

        ds = 0.2
        bst = nel.BinnedSpikeTrainArray(sta, ds=ds)

        # Verify BST's attributes are same as those
        # passed to the constructor
        assert bst.ds == ds

        # Verify BST's attributes are inherited from STA
        assert bst.fs == sta.fs
        assert bst.series_ids == sta.series_ids
        assert bst.series_labels == sta.series_labels
        assert bst.series_tags == sta.series_tags
        assert bst.label == sta.label

        # Verify BST's eventarray's attributes are also
        # inherited from STA
        assert bst.eventarray.fs == sta.fs
        assert bst.eventarray.series_ids == sta.series_ids
        assert bst.eventarray.series_labels == sta.series_labels
        assert bst.eventarray.series_tags == sta.series_tags
        assert bst.eventarray.label == sta.label

        # Verify other attributes
        assert bst.n_series == 1

    def test_indexing_1(self):
        bst = nel.SpikeTrainArray(
            [
                [1, 2, 3, 4, 5, 6, 7, 8, 9.5, 10, 10.5, 11.4, 15, 18, 19, 20, 21],
                [4, 8, 17],
            ],
            support=nel.EpochArray([[0, 8], [12, 22]]),
            fs=1,
        ).bin(ds=1)
        data = bst.data

        bst._desc = "test case for bst"

        expected_bins = np.array([2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 20, 21, 22])
        expected_bin_centers = np.array(
            [2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 12.5, 13.5, 20.5, 21.5]
        )
        expected_binned_support = np.array([[0, 5], [6, 7], [8, 9]])

        bst_indexed = bst[nel.EpochArray([[2, 8], [9, 14], [19.5, 25]]), 1]

        assert bst_indexed.n_series == 1

        # binned support is an int array and should be exact. The others
        # are floats so we use np.allclose
        assert bst_indexed.binned_support.dtype.kind in ("i", "u")
        assert np.all(bst_indexed.binned_support == expected_binned_support)
        assert np.allclose(bst_indexed.bins, expected_bins)
        assert np.allclose(bst_indexed.bin_centers, expected_bin_centers)

        # make sure original object's data didn't get mutated when indexing
        assert np.all(bst.data == data)

        # make sure metadata didn't get lost!
        assert bst_indexed._desc == bst._desc

    def test_indexing_2(self):
        # support indexing by list
        bst = nel.SpikeTrainArray(
            [1, 2, 3, 4, 5, 6, 7, 8, 9.5, 10, 10.5, 11.4, 15, 18, 19, 20, 21],
            support=nel.EpochArray([[0, 8], [10, 12], [15, 22]]),
            fs=1,
        ).bin(ds=1)

        bst_indexed = bst[[0, 1, 2]]
        assert bst_indexed.n_intervals == 3

        # Now test if we don't take all epochs, the original object
        # should not have been mutated
        bst_indexed = bst[[1, 2]]
        assert bst_indexed.n_intervals == 2
        assert bst.n_intervals == 3

    def test_empty(self):
        bst = nel.SpikeTrainArray(
            [[3, 4, 5, 6, 7], [2, 4, 5]], support=nel.EpochArray([0, 8]), fs=1
        ).bin(ds=1)

        desc = "test case for bst"
        bst._desc = desc
        n_series = bst.n_series

        bst1 = bst.empty(inplace=False)
        bst.empty(inplace=True)

        assert bst.binned_support is None
        assert bst.bin_centers is None
        assert bst.bins is None
        assert bst.eventarray.isempty
        assert bst.n_series == n_series
        assert bst._desc == desc
        assert bst.support.isempty

        # Emptying should be consistent whether we do it
        # in place or not
        assert bst1.binned_support == bst.binned_support
        assert bst1.bin_centers == bst.bin_centers
        assert bst1.bins == bst.bins
        assert bst1.eventarray.isempty
        assert bst1._desc == bst._desc
        assert bst1.support.isempty

    def copy_without_data(self):
        bst = nel.SpikeTrainArray(
            [[3, 4, 5, 6, 7], [2, 4, 5]], support=nel.EpochArray([0, 8]), fs=1
        ).bin(ds=1)

        desc = "test case for bst"
        bst._desc = desc

        bst_copied = bst._copy_without_data()

        assert bst_copied.n_series == bst.n_series
        assert bst._desc == desc
        assert bst.isempty
        assert bst.eventarray.isempty

    def test_bst_mean1(self):
        bst = nel.SpikeTrainArray(
            [[3, 4, 5, 6, 7], [2, 4, 5]], support=nel.EpochArray([0, 8]), fs=1
        ).bin(ds=1)

        assert np.array(bst.mean() == np.array([0.625, 0.375])).all()
        assert np.array(
            bst.mean(axis=0) == np.array([0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 0.5, 0.5])
        ).all()
        assert np.array(bst.mean(axis=1) == np.array([0.625, 0.375])).all()

    def test_bst_mean2(self):
        bst = nel.SpikeTrainArray(
            [[3, 4, 5, 6, 7]], support=nel.EpochArray([0, 8]), fs=1
        ).bin(ds=1)

        assert np.array(bst.mean() == 0.625).all()
        assert np.array(
            bst.mean(axis=0) == np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        ).all()
        assert np.array(bst.mean(axis=1) == 0.625).all()


class TestSpikeTrainArrayEtienne:
    def test_1(self):
        sta = nel.SpikeTrainArray([[], [], []])
        assert sta.n_units == 3  # failed before updates

    def test_2(self):
        sta = nel.SpikeTrainArray([[], [], [3]])
        assert sta.n_units == 3

    def test_3(self):
        sta = nel.SpikeTrainArray([[1], [2], [3]])
        assert sta.n_units == 3  # failed before updates

    def test_4(self):
        sta = nel.SpikeTrainArray([1])
        assert sta.n_units == 1

    def test_5(self):
        sta = nel.SpikeTrainArray([])
        assert sta.n_units == 1  # failed before updates

    def test_6(self):
        sta = nel.SpikeTrainArray([[]])
        assert sta.n_units == 1  # failed before updates

    def test_7(self):
        sta = nel.SpikeTrainArray(1)
        assert sta.n_units == 1

    def test_8(self):
        sta = nel.SpikeTrainArray([[1, 2], [3, 4]])
        assert sta.n_units == 2

    def test_9(self):
        sta = nel.SpikeTrainArray([[1, 2, 3]])
        assert sta.n_units == 1

    def test_10(self):
        sta = nel.SpikeTrainArray([1, 2, 3])
        assert sta.n_units == 1

    def test_11(self):
        sta = nel.SpikeTrainArray([[1, 2, 3], []])
        assert sta.n_units == 2

    def test_12(self):
        sta = nel.SpikeTrainArray(empty=True)
        assert sta.n_units == 0

    def test_13(self):
        sta = nel.SpikeTrainArray([[[3, 4], [4], [2]]])  # failed before updates
        assert sta.n_units == 3

    def test_14(self):
        sta = nel.SpikeTrainArray([[3, 4], [4], [2]])
        assert sta.n_units == 3

    def test_15(self):
        sta = nel.SpikeTrainArray(
            [[1, 2, 3, 5, 10, 11, 12, 15], [1, 2, 3, 5, 10, 11, 12, 15]], fs=5
        )
        sta = sta.partition(n_epochs=5)
        for aa, bb in zip(
            ragged_array([np.array([1, 2, 3]), np.array([1, 2, 3])]), sta.iloc[0].data
        ):
            assert np.allclose(aa, bb)

    def test_16(self):
        sta = nel.SpikeTrainArray(
            [[1, 2, 3, 5, 10, 11, 12, 15], [1, 2, 3, 5, 10, 11, 12, 15]], fs=5
        )
        sta = sta.partition(n_epochs=5)
        for aa, bb in zip(
            ragged_array([np.array([5, 15]), np.array([5, 15])]),
            sta.iloc[[1, 4], :].data,
        ):
            assert np.allclose(aa, bb)


def test_eventarray_interval_slice_many_empty_intervals_preserves_order():
    sta = nel.SpikeTrainArray(
        [[1, 3, 5, 7], [2, 4, 6, 8]],
        support=nel.EpochArray([0, 10]),
        fs=1,
    )

    sliced = sta[nel.EpochArray([[0, 0.5], [2.5, 3.5], [9, 9.5]])]

    assert sliced.n_series == 2
    assert np.allclose(sliced.data[0], np.array([3]))
    assert np.allclose(sliced.data[1], np.array([]))


def test_eventarray_interval_slice_all_empty_single_series_shape():
    sta = nel.SpikeTrainArray([1, 2], support=nel.EpochArray([0, 10]), fs=1)

    sliced = sta[nel.EpochArray([3, 4])]

    assert sliced.n_series == 1
    assert sliced.data.shape == (1, 0)


def test_eventarray_interval_slice_multiseries_jagged_result():
    sta = nel.SpikeTrainArray(
        [[0.5, 1.5, 3.5, 8.0], [2.0, 2.5], [1.0, 4.0, 9.0]],
        support=nel.EpochArray([0, 10]),
        fs=1,
    )

    sliced = sta[nel.EpochArray([[1, 3], [7, 9]])]

    expected = ragged_array(
        [np.array([1.5, 8.0]), np.array([2.0, 2.5]), np.array([1.0])]
    )
    for actual, target in zip(sliced.data, expected):
        assert np.allclose(actual, target)


def test_restrict_event_series_to_intervals_matches_reference():
    rng = np.random.default_rng(20260514)
    events = np.sort(rng.uniform(0, 100, size=1000))
    starts = np.arange(0, 100, 0.5)
    intervals = np.column_stack((starts, starts + 0.1))

    restricted, _ = _restrict_event_series_to_intervals(events, intervals)
    reference = np.concatenate(
        [
            events[start:stop]
            for start, stop in np.column_stack(
                (
                    np.searchsorted(events, intervals[:, 0]),
                    np.searchsorted(events, intervals[:, 1]),
                )
            )
        ]
    )

    assert np.allclose(restricted, reference)


def test_restrict_event_series_to_intervals_randomized_stress():
    rng = np.random.default_rng(20260515)

    cases = [
        np.array([], dtype=float),
        np.array([0.0, 1.0, 1.5, 2.0, 9.5]),
        np.sort(rng.uniform(0, 25, size=200)),
        np.sort(rng.uniform(0, 25, size=1500)),
    ]

    for events in cases:
        for _ in range(20):
            starts = np.sort(rng.uniform(-2, 27, size=40))
            widths = rng.uniform(0.0, 0.3, size=starts.size)
            intervals = np.column_stack((starts, starts + widths))
            intervals = nel.EpochArray(intervals).merge().data

            restricted, n_kept = _restrict_event_series_to_intervals(events, intervals)
            expected = _reference_restrict_events(events, intervals)

            assert np.allclose(restricted, expected)
            assert n_kept == expected.size
            assert restricted.dtype == np.asarray(events).dtype


def test_eventarray_interval_slice_boundary_semantics():
    sta = nel.SpikeTrainArray(
        [[1.0, 2.0, 3.0], [0.999, 1.0, 1.999, 2.0]],
        support=nel.EpochArray([0, 4]),
        fs=1,
    )

    sliced = sta[nel.EpochArray([[1.0, 2.0], [3.0, 3.5]])]

    assert np.allclose(sliced.data[0], np.array([1.0, 3.0]))
    assert np.allclose(sliced.data[1], np.array([1.0, 1.999]))


def test_spiketrainarray_interval_slice_randomized_matches_reference():
    rng = np.random.default_rng(20260515)
    series = [np.sort(rng.uniform(0, 30, size=size)) for size in (0, 1, 50, 250, 400)]
    sta = nel.SpikeTrainArray(series, support=nel.EpochArray([0, 30]), fs=1)
    original = [events.copy() for events in sta.data]
    starts = np.sort(rng.uniform(0, 29.8, size=45))
    intervals = nel.EpochArray(np.column_stack((starts, starts + 0.05))).merge()

    sliced = sta[intervals]

    assert sliced.n_series == len(series)
    for actual, events in zip(sliced.data, series):
        assert np.allclose(actual, _reference_restrict_events(events, intervals.data))
    for actual, expected in zip(sta.data, original):
        assert np.allclose(actual, expected)


def test_spiketrainarray_single_series_interval_slice_matches_reference():
    events = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 8.0, 9.0])
    intervals = nel.EpochArray([[0.0, 1.0], [1.5, 1.6], [8.5, 9.5]]).merge()
    sta = nel.SpikeTrainArray(events, support=nel.EpochArray([0, 10]), fs=1)

    sliced = sta[intervals]

    assert sliced.n_series == 1
    assert sliced.data.shape == (1, 4)
    assert np.allclose(
        sliced.data[0], _reference_restrict_events(events, intervals.data)
    )


def test_restrict_event_series_to_intervals_empty_inputs():
    intervals = np.array([[0, 1], [2, 3]])

    restricted, n_kept = _restrict_event_series_to_intervals(np.array([]), intervals)

    assert restricted.size == 0
    assert n_kept == 0


def test_restrict_event_series_to_intervals_no_hits():
    events = np.array([10.0, 11.0])
    intervals = np.array([[0, 1], [2, 3]])

    restricted, n_kept = _restrict_event_series_to_intervals(events, intervals)

    assert restricted.size == 0
    assert restricted.dtype == events.dtype
    assert n_kept == 0


def test_restrict_event_series_to_intervals_object_wrapper():
    events = np.array([1.0, 2.0, 3.0], dtype=object)
    intervals = np.array([[1.5, 3.5]])

    restricted, n_kept = _restrict_event_series_to_intervals(events, intervals)

    assert np.allclose(restricted, np.array([2.0, 3.0]))
    assert restricted.dtype == float
    assert n_kept == 2
