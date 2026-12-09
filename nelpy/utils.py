"""This module contains helper functions and utilities for nelpy."""

__all__ = [
    "spatial_information",
    "frange",
    "swap_cols",
    "swap_rows",
    "pairwise",
    "is_sorted",
    "linear_merge",
    "PrettyDuration",
    "ddt_asa",
    "locsmooth",
    "savgol_filter",
    "get_contiguous_segments",
    "get_events_boundaries",
    "get_threshold_crossing_epochs",
    "_bst_get_bins",
    "kernel_rate",
    "kernel_bandwidth",
]

import copy
import logging
import operator
from collections import namedtuple
from itertools import tee
from math import floor

import numba
import numpy as np
from numpy import ceil, log
from scipy.ndimage import gaussian_filter as scipy_gaussian_filter
from scipy.ndimage import gaussian_filter1d
from scipy.signal import hilbert
from scipy.signal import savgol_filter as scipy_savgol_filter
from scipy.special import erf, ndtr

from . import core  # so that core.RegularlySampledAnalogSignalArray is exposed
from .utils_.decorators import keyword_deprecation

logger = logging.getLogger(__name__)

try:
    from scipy.fft import next_fast_len  # scipy 1.*
except ImportError:
    from scipy.fftpack import next_fast_len  # scipy 0.*


# def sub2ind(array_shape, rows, cols):
#     ind = rows*array_shape[1] + cols
#     ind[ind < 0] = -1
#     ind[ind >= array_shape[0]*array_shape[1]] = -1
#     return ind

# def ind2sub(array_shape, ind):
#     # see also np.unravel_index(ind, array.shape)
#     ind[ind < 0] = -1
#     ind[ind >= array_shape[0]*array_shape[1]] = -1
#     rows = (ind.astype('int') / array_shape[1])
#     cols = ind % array_shape[1]
#     return (rows, cols)


def ragged_array(arr):
    """
    Convert a list of arrays into a ragged array (object dtype).

    Parameters
    ----------
    arr : list of np.ndarray
        List of arrays to combine into a ragged array.

    Returns
    -------
    out : np.ndarray
        Ragged array of dtype object.

    Examples
    --------
    >>> ragged_array([np.arange(3), np.arange(5)])
    array([array([0, 1, 2]), array([0, 1, 2, 3, 4])], dtype=object)
    """
    n_elem = len(arr)
    out = np.array(n_elem * [None])
    for ii in range(out.shape[0]):
        out[ii] = arr[ii]
    return out


def asa_indices_within_epochs(asa, intervalarray):
    """
    Return indices of ASA within epochs.

    Parameters
    ----------
    asa : AnalogSignalArray
        AnalogSignalArray object.
    intervalarray : IntervalArray
        IntervalArray containing epochs of interest.

    Returns
    -------
    indices : np.ndarray
        Array of shape (n_epochs, 2) containing [start, stop] indices
        for each epoch, so that data can be associated with
        asa._data[:,start:stop] for each epoch.

    Examples
    --------
    >>> epochs = nelpy.EpochArray([[0, 10], [20, 30]])
    >>> indices = asa_indices_within_epochs(asa, epochs)
    >>> data_in_epochs = [asa._data[:, start:stop] for start, stop in indices]
    """
    indices = []
    intervalarray = intervalarray[asa.support]
    for interval in intervalarray.merge().data:
        a_start = interval[0]
        a_stop = interval[1]
        frm, to = np.searchsorted(asa._abscissa_vals, (a_start, a_stop))
        indices.append((frm, to))
    indices = np.array(indices, ndmin=2)

    return indices


def frange(start, stop, step):
    """
    Generate a range of floating point values with a given step size.

    Parameters
    ----------
    start : float
        Start value.
    stop : float
        Stop value (exclusive).
    step : float
        Step size.

    Returns
    -------
    out : np.ndarray
        Array of values from start to stop (exclusive) with given step.

    Examples
    --------
    >>> frange(0, 1, 0.2)
    array([0. , 0.2, 0.4, 0.6, 0.8])
    """
    num_steps = int(np.floor((stop - start) / step))
    return np.linspace(start, stop, num=num_steps, endpoint=False)


def spatial_information(ratemap, Pi=1):
    """Compute the spatial information and firing sparsity...

    The specificity index examines the amount of information
    (in bits) that a single spike conveys about the animal's
    location (i.e., how well cell firing predicts the animal's
    location).The spatial information content of cell discharge was
    calculated using the formula:
        information content = \\Sum P_i(R_i/R)log_2(R_i/R)
    where i is the bin number, P_i, is the probability for occupancy
    of bin i, R_i, is the mean firing rate for bin i, and R is the
    overall mean firing rate.

    In order to account for the effects of low firing rates (with
    fewer spikes there is a tendency toward higher information
    content) or random bursts of firing, the spike firing
    time-series was randomly offset in time from the rat location
    time-series, and the information content was calculated. A
    distribution of the information content based on 100 such random
    shifts was obtained and was used to compute a standardized score
    (Zscore) of information content for that cell. While the
    distribution is not composed of independent samples, it was
    nominally normally distributed, and a Z value of 2.29 was chosen
    as a cut-off for significance (the equivalent of a one-tailed
    t-test with P = 0.01 under a normal distribution).

    Reference(s)
    ------------
    Markus, E. J., Barnes, C. A., McNaughton, B. L., Gladden, V. L.,
        and Skaggs, W. E. (1994). "Spatial information content and
        reliability of hippocampal CA1 neurons: effects of visual
        input", Hippocampus, 4(4), 410-421.

    Parameters
    ----------
    ratemap : array of shape (n_units, n_bins)
        Rate map in Hz.

    Pi : numpy.ndarray
        A probability distribution over the bins of the rate map. If not
        provided, it is assumed to be uniform.
    Returns
    -------
    si : array of shape (n_units,)
        spatial information (in bits per spike)
    """
    # convert Pi to probability distribution
    Pi[np.isnan(Pi) | (Pi == 0)] = np.finfo(float).eps
    Pi = Pi / (np.sum(Pi) + np.finfo(float).eps)

    ratemap = copy.deepcopy(ratemap)
    # ensure that the ratemap always has nonzero firing rates,
    # otherwise the spatial information might return NaNs:
    ratemap[np.isnan(ratemap) | (ratemap == 0)] = np.finfo(float).eps

    # Handle N-dimensional ratemaps (n_units, *spatial_dims)
    if len(ratemap.shape) < 2:
        raise TypeError(
            "rate map must have at least 2 dimensions (n_units, *spatial_dims)!"
        )

    # Sum over all spatial dimensions to get mean firing rate for each unit
    spatial_axes = tuple(range(1, len(ratemap.shape)))
    R = (ratemap * Pi).sum(axis=spatial_axes)  # mean firing rate for each unit

    # Compute spatial information for each unit
    # We need to compute sum over spatial bins of: Pi * (Ri/R) * log2(Ri/R)
    # where Ri is the firing rate in each spatial bin

    si = np.zeros(ratemap.shape[0])  # one value per unit

    for unit_idx in range(ratemap.shape[0]):
        unit_ratemap = ratemap[unit_idx]  # spatial dimensions only
        unit_mean_rate = R[unit_idx]

        # Compute (Ri / R) * log2(Ri / R) for each spatial bin
        rate_ratio = unit_ratemap / unit_mean_rate
        log_term = rate_ratio * np.log2(rate_ratio)

        # Weight by occupancy probability and sum over all spatial dimensions
        si[unit_idx] = np.sum(Pi * log_term)

    return si


def information_rate(ratemap, Pi=1):
    """
    This computes the spatial information rate of cell spikes given variable x in
    bits/second.

    Parameters
    ----------
    ratemap : numpy.ndarray
        A firing rate map, any number of dimensions.
    Pi : numpy.ndarray
        A probability distribution over the bins of the rate map. If not
        provided, it is assumed to be uniform.

    Returns
    -------
    ir : numpy.ndarray
        The information rate of the cell, in bits/second.

    """
    # convert Pi to probability distribution
    Pi[np.isnan(Pi) | (Pi == 0)] = np.finfo(float).eps
    Pi = Pi / (np.sum(Pi) + np.finfo(float).eps)

    # Handle N-dimensional ratemaps (n_units, *spatial_dims)
    if len(ratemap.shape) < 2:
        raise TypeError(
            "rate map must have at least 2 dimensions (n_units, *spatial_dims)!"
        )

    # Sum over all spatial dimensions to get mean firing rate for each unit
    spatial_axes = tuple(range(1, len(ratemap.shape)))
    R = (ratemap * Pi).sum(axis=spatial_axes)
    return spatial_information(ratemap, Pi) * R


def spatial_selectivity(ratemap, Pi=1):
    """
    The selectivity measure max(rate)/mean(rate)  of the cell. The more
    tightly concentrated the cell's activity, the higher the selectivity.
    A cell with no spatial tuning at all will have a selectivity of 1.

    Parameters
    ----------
    rate_map : numpy.ndarray
        A firing rate map, any number of dimensions.
    Pi : numpy.ndarray
        A probability distribution of the occupancy of each bin in the
        rate map. If not provided, the occupancy will be assumed to be uniform.

    Returns
    -------
    out : float
        selectivity
    """
    # convert Pi to probability distribution
    Pi[np.isnan(Pi) | (Pi == 0)] = np.finfo(float).eps
    Pi = Pi / (np.sum(Pi) + np.finfo(float).eps)

    # Handle N-dimensional ratemaps (n_units, *spatial_dims)
    if len(ratemap.shape) < 2:
        raise TypeError(
            "rate map must have at least 2 dimensions (n_units, *spatial_dims)!"
        )

    # Sum over all spatial dimensions to get mean firing rate for each unit
    spatial_axes = tuple(range(1, len(ratemap.shape)))
    R = (ratemap * Pi).sum(axis=spatial_axes)

    # Get maximum rate over all spatial dimensions for each unit
    max_rate = np.max(ratemap, axis=spatial_axes)
    return max_rate / R


def spatial_sparsity(ratemap, Pi=1):
    """Compute the firing sparsity...
    Compute sparsity of a rate map, The sparsity  measure is an adaptation
    to space. The adaptation measures the fraction of the environment  in which
    a cell is  active. A sparsity of, 0.1 means that the place field of the
    cell occupies 1/10 of the area the subject traverses

    Parameters
    ----------
    rate_map : numpy.ndarray
        A firing rate map, any number of dimensions.
    Pi : numpy.ndarray
        A probability distribution over the bins of the rate map. If not
        provided, it is assumed to be uniform.
    Returns
    -------
    out : float
        sparsity

    References
    ----------
    .. [2] Skaggs, W. E., McNaughton, B. L., Wilson, M., & Barnes, C. (1996).
    Theta phase precession in hippocampal neuronal populations and the
    compression of temporal sequences. Hippocampus, 6, 149-172.

    Parameters
    ----------

    ratemap : array of shape (n_units, n_bins)
        Rate map in Hz.
    Pi : array of shape (n_bins,)
        Occupancy of the animal.
    Returns
    -------
    sparsity: array of shape (n_units,)
        sparsity (in percent) for each unit
    """

    Pi[np.isnan(Pi) | (Pi == 0)] = np.finfo(float).eps
    Pi = Pi / (np.sum(Pi) + np.finfo(float).eps)

    ratemap = copy.deepcopy(ratemap)
    # ensure that the ratemap always has nonzero firing rates,
    # otherwise the spatial information might return NaNs:
    ratemap[np.isnan(ratemap) | (ratemap == 0)] = np.finfo(float).eps

    # Handle N-dimensional ratemaps (n_units, *spatial_dims)
    if len(ratemap.shape) < 2:
        raise TypeError(
            "rate map must have at least 2 dimensions (n_units, *spatial_dims)!"
        )

    # Sum over all spatial dimensions to get mean firing rate for each unit
    spatial_axes = tuple(range(1, len(ratemap.shape)))
    R = (ratemap * Pi).sum(axis=spatial_axes)

    # Compute average squared rate over all spatial dimensions
    avg_sqr_rate = np.sum(ratemap**2 * Pi, axis=spatial_axes)

    return R**2 / avg_sqr_rate


def _bst_get_bins_inside_interval(interval, ds, w=1):
    """(np.array) Return bin edges entirely contained inside an interval.

    Bin edges always start at interval.start, and continue for as many
    bins as would fit entirely inside the interval.

    NOTE 1: there are (n+1) bin edges associated with n bins.

    WARNING: if an interval is smaller than ds, then no bin will be
            associated with the particular interval.

    NOTE 2: nelpy uses half-open intervals [a,b), but if the bin
            width divides b-a, then the bins will cover the entire
            range. For example, if interval = [0,2) and ds = 1, then
            bins = [0,1,2], even though [0,2] is not contained in
            [0,2). There might be numerical precision deviations from this?

    Parameters
    ----------
    interval : EpochArray
        EpochArray containing a single interval with a start, and stop
    ds : float
        Time bin width, in seconds.
    w : number of bins to use in a sliding window mode. Default is 1 (no sliding window).
        For example, 40 ms bins, with a stride of 5 ms, can be achieved by using (ds=0.005, w=8)
        For now, w has to be an integer, and therefore 5 second bins, with a stride of 2 seconds
        are not supported within this framework.

    Returns
    -------
    bins : array
        Bin edges in an array of shape (n+1,) where n is the number
        of bins
    centers : array
        Bin centers in an array of shape (n,) where n is the number
        of bins
    """

    if interval.length < ds:
        return None, None

    n_bins = int(np.floor(interval.length / ds))  # number of bins

    # linspace is better than arange for non-integral steps
    bins = np.linspace(interval.start, interval.start + n_bins * ds, n_bins + 1)

    if w > 1:
        wn_bins = np.max((1, n_bins - w + 1))
        wn_bins = bins[: wn_bins + 1] + w / 2 * ds - ds / 2
        bins = wn_bins

    centers = bins[:-1] + (ds / 2)

    return bins, centers


def _bst_get_bins(intervalArray, ds, w=1):
    """
    Get bin edges and centers for binned spike train analysis.

    Parameters
    ----------
    intervalArray : IntervalArray
        Array of intervals to create bins for.
    ds : float
        Time bin width in seconds.
    w : int, optional
        Number of bins to use in sliding window mode. Default is 1 (no sliding).
        For example, 40 ms bins with 5 ms stride: (ds=0.005, w=8).

    Returns
    -------
    bins : np.ndarray
        Array of bin edges.
    bin_centers : np.ndarray
        Array of bin centers.
    binned_support : np.ndarray
        Support indices for binned data.
    support : IntervalArray
        Support intervals for the binned data.

    Notes
    -----
    For use with bins that are contained wholly inside the intervals.
    """
    b = []  # bin list
    c = []  # centers list
    left_edges = []
    right_edges = []
    counter = 0
    for interval in intervalArray:
        bins, centers = _bst_get_bins_inside_interval(interval=interval, ds=ds, w=w)
        if bins is not None:
            left_edges.append(counter)
            counter += len(centers) - 1
            right_edges.append(counter)
            counter += 1
            b.extend(bins.tolist())
            c.extend(centers.tolist())
    bins = np.array(b)
    bin_centers = np.array(c)

    le = np.array(left_edges)
    le = le[:, np.newaxis]
    re = np.array(right_edges)
    re = re[:, np.newaxis]
    binned_support = np.hstack((le, re))
    lengths = np.atleast_1d((binned_support[:, 1] - binned_support[:, 0] + 1).squeeze())
    support_starts = bins[np.insert(np.cumsum(lengths + 1), 0, 0)[:-1]]
    support_stops = bins[np.insert(np.cumsum(lengths + 1) - 1, 0, 0)[1:]]
    supportdata = np.vstack([support_starts, support_stops]).T
    support = type(intervalArray)(supportdata)  # set support to TRUE bin support

    return bins, bin_centers, binned_support, support


@keyword_deprecation(replace_x_with_y={"bw": "truncate"})
def get_mua(st, ds=None, sigma=None, truncate=None, _fast=True):
    """Compute the multiunit activity (MUA) from a spike train.

    Parameters
    ----------
    st : SpikeTrainArray
        SpikeTrainArray containing one or more units.
     -- OR --
    st : BinnedSpikeTrainArray
        BinnedSpikeTrainArray containing multiunit activity.
    ds : float, optional
        Time step in which to bin spikes. Default is 1 ms.
    sigma : float, optional
        Standard deviation (in seconds) of Gaussian smoothing kernel.
        Default is 10 ms. If sigma==0 then no smoothing is applied.
    truncate : float, optional
        Bandwidth of the Gaussian filter. Default is 6.

    Returns
    -------
    mua : AnalogSignalArray
        AnalogSignalArray with MUA.
    """

    if ds is None:
        ds = 0.001  # 1 ms bin size
    if sigma is None:
        sigma = 0.01  # 10 ms standard deviation
    if truncate is None:
        truncate = 6

    if isinstance(st, core.EventArray):
        # bin spikes, so that we can count the spikes
        mua_binned = st.bin(ds=ds).flatten()
    elif isinstance(st, core.BinnedEventArray):
        mua_binned = st.flatten()
        ds = mua_binned.ds
    else:
        raise TypeError("st has to be one of (SpikeTrainArray, BinnedSpikeTrainArray)")

    # make sure data type is float, so that smoothing works, and convert to rate
    mua_binned._data = mua_binned._data.astype(float) / ds

    # TODO: now that we can simply cast from BST to ASA and back, the following logic could be simplified:
    # put mua rate inside an AnalogSignalArray
    if _fast:
        mua = core.AnalogSignalArray([], empty=True)
        mua._data = mua_binned.data
        mua._abscissa_vals = mua_binned.bin_centers
        mua._abscissa.support = mua_binned.support
    else:
        mua = core.AnalogSignalArray(
            mua_binned.data, timestamps=mua_binned.bin_centers, fs=1 / ds
        )

    mua._fs = 1 / ds

    if (sigma != 0) and (truncate > 0):
        mua = gaussian_filter(mua, sigma=sigma, truncate=truncate)

    return mua


def is_odd(n):
    """
    Check if a number is odd.

    Parameters
    ----------
    n : int
        Integer to check.

    Returns
    -------
    bool
        True if n is odd, False if n is even.

    Examples
    --------
    >>> is_odd(3)
    True
    >>> is_odd(4)
    False
    >>> is_odd(-1)
    True
    """
    return bool(n & 1)


def swap_cols(arr, frm, to):
    """
    Swap columns of a 2D numpy array.

    Parameters
    ----------
    arr : np.ndarray
        2D array to modify.
    frm : int
        Index of first column to swap.
    to : int
        Index of second column to swap.

    Returns
    -------
    None
        Modifies array in-place.

    Examples
    --------
    >>> arr = np.array([[1, 2, 3], [4, 5, 6]])
    >>> swap_cols(arr, 0, 2)
    >>> arr
    array([[3, 2, 1],
           [6, 5, 4]])
    """
    if arr.ndim > 1:
        arr[:, [frm, to]] = arr[:, [to, frm]]
    else:
        arr[frm], arr[to] = arr[to], arr[frm]


def swap_rows(arr, frm, to):
    """
    Swap rows of a 2D numpy array.

    Parameters
    ----------
    arr : np.ndarray
        2D array to modify.
    frm : int
        Index of first row to swap.
    to : int
        Index of second row to swap.

    Returns
    -------
    None
        Modifies array in-place.

    Examples
    --------
    >>> arr = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    >>> swap_rows(arr, 0, 2)
    >>> arr
    array([[7, 8, 9],
           [4, 5, 6],
           [1, 2, 3]])
    """
    if arr.ndim > 1:
        arr[[frm, to], :] = arr[[to, frm], :]
    else:
        arr[frm], arr[to] = arr[to], arr[frm]


def pairwise(iterable):
    """
    Return a zip of all neighboring pairs in an iterable.

    Parameters
    ----------
    iterable : iterable
        Input iterable.

    Returns
    -------
    pairs : zip
        Iterator of pairs (a, b).

    Examples
    --------
    >>> list(pairwise([2, 3, 6, 8, 7]))
    [(2, 3), (3, 6), (6, 8), (8, 7)]
    """
    a, b = tee(iterable)
    next(b, None)
    return zip(a, b)


def argsort(seq):
    """
    Return indices that would sort a sequence.

    Parameters
    ----------
    seq : sequence
        Sequence to sort (list, tuple, array, etc.).

    Returns
    -------
    indices : list
        List of indices that would sort the sequence.

    Examples
    --------
    >>> argsort([3, 1, 4, 1, 5])
    [1, 3, 0, 2, 4]
    >>> seq = ["c", "a", "b"]
    >>> [seq[i] for i in argsort(seq)]
    ['a', 'b', 'c']

    Notes
    -----
    Based on http://stackoverflow.com/questions/3071415/efficient-method-to-calculate-the-rank-vector-of-a-list-in-python
    """
    return sorted(range(len(seq)), key=seq.__getitem__)


def is_sorted_general(iterable, key=lambda a, b: a <= b):
    """
    Check if an iterable is sorted according to a custom key function.

    Parameters
    ----------
    iterable : iterable
        Sequence to check.
    key : callable, optional
        Function that takes two elements and returns True if they are in order.
        Default is lambda a, b: a <= b (monotonic increasing).

    Returns
    -------
    bool
        True if iterable is sorted according to key function.

    Examples
    --------
    >>> is_sorted_general([1, 2, 3, 4])
    True
    >>> is_sorted_general([4, 3, 2, 1])
    False
    >>> is_sorted_general([4, 3, 2, 1], key=lambda a, b: a >= b)  # decreasing
    True
    """
    return all(key(a, b) for a, b in pairwise(iterable))


def is_sorted(x, chunk_size=None):
    """
    Check if a 1D array, list, or tuple is monotonically increasing (sorted).

    Parameters
    ----------
    x : array-like
        1D array, list, or tuple to check.
    chunk_size : int, optional
        Size of chunks to check at a time (for large arrays).

    Returns
    -------
    sorted : bool
        True if x is sorted, False otherwise.

    Examples
    --------
    >>> is_sorted([1, 2, 3])
    True
    >>> is_sorted([1, 3, 2])
    False
    """

    if not isinstance(x, (tuple, list, np.ndarray)):
        raise TypeError("Unsupported type {}".format(type(x)))

    x = np.atleast_1d(np.array(x).squeeze())
    if x.ndim > 1:
        raise ValueError("Input x must be 1-dimensional")

    if chunk_size is None:
        chunk_size = 500000
    stop = x.size
    for chunk_start in range(0, stop, chunk_size):
        chunk_stop = int(min(stop, chunk_start + chunk_size + 1))
        chunk = x[chunk_start:chunk_stop]
        if not np.all(chunk[:-1] <= chunk[1:]):
            return False
    return True


def linear_merge(list1, list2):
    """
    Merge two sorted lists in linear time.

    Parameters
    ----------
    list1 : list or np.ndarray
        First sorted list.
    list2 : list or np.ndarray
        Second sorted list.

    Returns
    -------
    merged : generator
        Generator yielding merged, sorted elements.

    Examples
    --------
    >>> list(linear_merge([1, 3, 5], [2, 4, 6]))
    [1, 2, 3, 4, 5, 6]
    >>> list(linear_merge([1, 2, 2, 3], [2, 2, 4, 4]))
    [1, 2, 2, 2, 2, 3, 4, 4]
    """

    # if any of the lists are empty, return the other (possibly also
    # empty) list: (this is necessary because having either list1 or
    # list2 be empty makes this quite a bit more complicated...)
    if isinstance(list1, (list, np.ndarray)):
        if len(list1) == 0:
            list2 = iter(list2)
            while True:
                try:
                    yield next(list2)
                except StopIteration:
                    return
    if isinstance(list2, (list, np.ndarray)):
        if len(list2) == 0:
            list1 = iter(list1)
            while True:
                try:
                    yield next(list1)
                except StopIteration:
                    return

    list1 = iter(list1)
    list2 = iter(list2)

    value1 = next(list1)
    value2 = next(list2)

    # We'll normally exit this loop from a next() call raising
    # StopIteration, which is how a generator function exits anyway.
    while True:
        if value1 <= value2:
            # Yield the lower value.
            try:
                yield value1
            except StopIteration:
                return
            try:
                # Grab the next value from list1.
                value1 = next(list1)
            except StopIteration:
                # list1 is empty.  Yield the last value we received from list2, then
                # yield the rest of list2.
                try:
                    yield value2
                except StopIteration:
                    return
                while True:
                    try:
                        yield next(list2)
                    except StopIteration:
                        return
        else:
            try:
                yield value2
            except StopIteration:
                return
            try:
                value2 = next(list2)

            except StopIteration:
                # list2 is empty.
                try:
                    yield value1
                except StopIteration:
                    return
                while True:
                    try:
                        yield next(list1)
                    except StopIteration:
                        return


def get_mua_events(
    mua,
    fs=None,
    minLength=None,
    maxLength=None,
    PrimaryThreshold=None,
    minThresholdLength=None,
    SecondaryThreshold=None,
):
    """Determine MUA/PBEs from multiunit activity.

    MUA : multiunit activity
    PBE : population burst event

    Parameters
    ----------
    mua : AnalogSignalArray
        AnalogSignalArray with one signal, namely the multiunit firing rate [in Hz].
    fs : float, optional
        Sampling frequency of mua, in Hz. If not specified, it will be inferred from
        mua.fs
    minLength : float, optional
    maxLength : float, optional
    PrimaryThreshold : float, optional
    SecondaryThreshold : float, optional
    minThresholdLength : float, optional

    Returns
    -------
    mua_epochs : EpochArray
        EpochArray containing all the MUA events / PBEs.

    Examples
    --------
    mua = get_mua(spiketrain)
    mua_epochs = get_mua_events(mua)
    PBEs = get_PBEs(spiketrain, min_active=5)
         = get_PBEs(get_mua_events(get_mua(*)), spiketrain, min_active=5)
    """

    if fs is None:
        fs = mua.fs
    if fs is None:
        raise ValueError("fs must either be specified, or must be contained in mua!")

    if PrimaryThreshold is None:
        PrimaryThreshold = mua.mean() + 3 * mua.std()
    if SecondaryThreshold is None:
        SecondaryThreshold = mua.mean()
    if minLength is None:
        minLength = 0.050  # 50 ms minimum event duration
    if maxLength is None:
        maxLength = 0.750  # 750 ms maximum event duration
    if minThresholdLength is None:
        minThresholdLength = 0.0

    # determine MUA event bounds:
    mua_bounds_idx, maxes, _ = get_events_boundaries(
        x=mua.data,
        PrimaryThreshold=PrimaryThreshold,
        SecondaryThreshold=SecondaryThreshold,
        minThresholdLength=minThresholdLength,
        minLength=minLength,
        maxLength=maxLength,
        ds=1 / fs,
    )

    if len(mua_bounds_idx) == 0:
        logging.warning("no mua events detected")
        return core.EpochArray(empty=True)

    # store MUA bounds in an EpochArray
    mua_epochs = core.EpochArray(mua.time[mua_bounds_idx])

    return mua_epochs


@keyword_deprecation(replace_x_with_y={"bw": "truncate"})
def get_PBEs(
    data,
    fs=None,
    ds=None,
    sigma=None,
    truncate=None,
    unsorted_id=0,
    min_active=None,
    minLength=None,
    maxLength=None,
    PrimaryThreshold=None,
    minThresholdLength=None,
    SecondaryThreshold=None,
):
    """Determine PBEs from multiunit activity or spike trains.

    Definitions
    -----------
    MUA : multiunit activity
    PBE : population burst event

    Summary
    -------
    This function can be used to identify PBE epochs from spike trains, binned
    spike trains, or multiunit activity (in the form of an AnalogSignalArray).

    It is recommended to either pass in a SpikeTrainArray or a
    BinnedSpikeTrainArray, so that a `min_active` number of sorted units can be
    set.

    It is also recommended that the unsorted units (but not noise artifacts!)
    should be included in the spike train that is used to estimate the PBEs. By
    default, unit_id=0 is assumed to be unsorted, but this can be changed, or if
    no unsorted units are present, you can set unsorted_id=None. Equivalently,
    if min_active=0, then no restriction will apply, and the unsorted_id will
    have no effect on the final PBE epochs.

    Examples
    --------
    PBE_epochs = get_PBEs(mua_asa)
    PBE_epochs = get_PBEs(spiketrain, min_active=5)
    PBE_epochs = get_PBEs(binnedspiketrain, min_active=5)

    Parameters
    ----------
    data : AnalogSignalArray
        AnalogSignalArray with one signal, namely the multiunit firing rate [in Hz].
     -- OR --
    data : SpikeTrainArray
        SpikeTrainArray with multiple units, including unsorted unit(s), but
        excluding any noise artifects.
     -- OR --
    data : BinnedSpikeTrainArray
        BinnedSpikeTrainArray containing multiunit activity.
    fs : float, optional
        Sampling frequency of mua, in Hz. If not specified, it will be inferred
        from data.
    ds : float, optional
        Time step in which to bin spikes. Default is 1 ms.
    sigma : float, optional
        Standard deviation (in seconds) of Gaussian smoothing kernel.
        Default is 10 ms. If sigma==0 then no smoothing is applied.
    truncate : float, optional
        Bandwidth of the Gaussian filter. Default is 6.
    unsorted_id : int, optional
        unit_id of the unsorted unit. Default is 0. If no unsorted unit is
        present, then set unsorted_id = None
    min_active : int, optional
        Minimum number of active units per event, excluding unsorted unit.
        Default is 5.
    minLength : float, optional
        Minimum event duration in seconds. Default is 50 ms.
    maxLength : float, optional
        Maximum event duration in seconds. Default is 750 ms.
    PrimaryThreshold : float, optional
        Primary threshold to exceed. Default is mean() + 3*std()
    SecondaryThreshold : float, optional
        Secondary threshold to fall back to. Default is mean().
    minThresholdLength : float, optional
        Minimum duration to stay above PrimaryThreshold. Default is 0 ms.

    Returns
    -------
    PBE_epochs : EpochArray
        EpochArray containing all the PBEs.

    Future improvements
    -------------------
    As of now, it is possible, but not easy to specify the Primary and Secondary
    thresholds for event detection. A slight change in API might be needed to
    make this specification more flexible.
    """

    if sigma is None:
        sigma = 0.01  # 10 ms standard deviation
    if truncate is None:
        truncate = 6

    if isinstance(data, core.AnalogSignalArray):
        # if we have only mua, then we cannot set (ds, unsorted_id, min_active)
        if ds is not None:
            raise ValueError(
                "if data is an AnalogSignalArray then ds cannot be specified!"
            )
        if unsorted_id:
            raise ValueError(
                "if data is an AnalogSignalArray then unsorted_id cannot be specified!"
            )
        if min_active is not None:
            raise ValueError(
                "if data is an AnalogSignalArray then min_active cannot be specified!"
            )
        mua = data
        mua._data = mua._data.astype(float)
        if (sigma != 0) and (truncate > 0):
            mua = gaussian_filter(mua, sigma=sigma, truncate=truncate)

    elif isinstance(data, (core.EventArray, core.BinnedEventArray)):
        # set default parameter values:
        if ds is None:
            ds = 0.001  # default 1 ms
        if min_active is None:
            min_active = 5
        mua = get_mua(data, ds=ds, sigma=sigma, truncate=truncate, _fast=True)
    else:
        raise TypeError(
            "data has to be one of (AnalogSignalArray, SpikeTrainArray, BinnedSpikeTrainArray)"
        )

    # set default parameter values:
    if fs is None:
        fs = mua.fs
    if minLength is None:
        minLength = 0.050  # 50 ms minimum event duration
    if maxLength is None:
        maxLength = 0.750  # 750 ms maximum event duration
    if minThresholdLength is None:
        minThresholdLength = 0.0
    # if PrimaryThreshold is None:
    #         PrimaryThreshold =
    # if SecondaryThreshold is None:
    #     SecondaryThreshold =
    PBE_epochs = get_mua_events(
        mua=mua,
        fs=fs,
        minLength=minLength,
        maxLength=maxLength,
        PrimaryThreshold=PrimaryThreshold,
        minThresholdLength=minThresholdLength,
        SecondaryThreshold=SecondaryThreshold,
    )

    # now require min_active number of sorted cells
    if isinstance(data, (core.EventArray, core.BinnedEventArray)):
        if min_active > 0:
            if unsorted_id is not None:
                # remove unsorted unit, if present:
                unit_ids = copy.deepcopy(data.unit_ids)
                try:
                    unit_ids.remove(unsorted_id)
                except ValueError:
                    pass
                # data_ = data._unit_subset(unit_ids)
                data_ = data.loc[:, unit_ids]
            else:
                data_ = data
            # determine number of active units per epoch:
            n_active = np.array([snippet.n_active for snippet in data_[PBE_epochs]])
            active_epochs_idx = np.argwhere(n_active > min_active).squeeze()
            # only keep those epochs where sufficiently many units are active:
            PBE_epochs = PBE_epochs[active_epochs_idx]
    return PBE_epochs


def get_contiguous_segments(
    data,
    *,
    step=None,
    assume_sorted=None,
    in_core=True,
    index=False,
    inclusive=False,
    fs=None,
    sort=None,
    in_memory=None,
):
    """Compute contiguous segments (seperated by step) in a list.

    Note! This function requires that a sorted list is passed.
    It first checks if the list is sorted O(n), and only sorts O(n log(n))
    if necessary. But if you know that the list is already sorted,
    you can pass assume_sorted=True, in which case it will skip
    the O(n) check.

    Returns an array of size (n_segments, 2), with each row
    being of the form ([start, stop]) [inclusive, exclusive].

    NOTE: when possible, use assume_sorted=True, and step=1 as explicit
          arguments to function call.

    WARNING! Step is robustly computed in-core (i.e., when in_core is
        True), but is assumed to be 1 when out-of-core.

    Examples
    -------
    >>> data = [1, 2, 3, 4, 10, 11, 12]
    >>> get_contiguous_segments(data)
    ([1,5], [10,13])
    >>> get_contiguous_segments(data, index=True)
    ([0,4], [4,7])

    Parameters
    ----------
    data : array-like
        1D array of sequential data, typically assumed to be integral (sample
        numbers).
    step : float, optional
        Expected step size for neighboring samples. Default uses numpy to find
        the median, but it is much faster and memory efficient to explicitly
        pass in step=1.
    assume_sorted : bool, optional
        If assume_sorted == True, then data is not inspected or re-ordered. This
        can be significantly faster, especially for out-of-core computation, but
        it should only be used when you are confident that the data is indeed
        sorted, otherwise the results from get_contiguous_segments will not be
        reliable.
    in_core : bool, optional
        If True, then we use np.diff which requires all the data to fit
        into memory simultaneously, otherwise we use groupby, which uses
        a generator to process potentially much larger chunks of data,
        but also much slower.
    index : bool, optional
        If True, the indices of segment boundaries will be returned. Otherwise,
        the segment boundaries will be returned in terms of the data itself.
        Default is False.
    inclusive : bool, optional
        If True, the boundaries are returned as [(inclusive idx, inclusive idx)]
        Default is False, and can only be used when index==True.

    Deprecated
    ----------
    in_memory : bool, optional
        This is equivalent to the new 'in-core'.
    sort : bool, optional
        This is equivalent to the new 'assume_sorted'
    fs : sampling rate (Hz) used to extend half-open interval support by 1/fs
    """

    # handle deprecated API calls:
    if in_memory:
        in_core = in_memory
        logging.warning("'in_memory' has been deprecated; use 'in_core' instead")
    if sort:
        assume_sorted = sort
        logging.warning("'sort' has been deprecated; use 'assume_sorted' instead")
    if fs:
        step = 1 / fs
        logger.warning("'fs' has been deprecated; use 'step' instead")

    if inclusive:
        assert index, "option 'inclusive' can only be used with 'index=True'"
    if in_core:
        data = np.asarray(data)

        if not assume_sorted:
            if not is_sorted(data):
                data = np.sort(data)  # algorithm assumes sorted list

        if step is None:
            step = np.median(np.diff(data))

        # assuming that data(t1) is sampled somewhere on [t, t+1/fs) we have a 'continuous' signal as long as
        # data(t2 = t1+1/fs) is sampled somewhere on [t+1/fs, t+2/fs). In the most extreme case, it could happen
        # that t1 = t and t2 = t + 2/fs, i.e. a difference of 2 steps.

        if np.any(np.diff(data) < step):
            logger.info(
                "some steps in the data are smaller than the requested step size."
            )

        breaks = np.argwhere(np.diff(data) >= 2 * step)
        starts = np.insert(breaks + 1, 0, 0)
        stops = np.append(breaks, len(data) - 1)
        bdries = np.vstack((data[starts], data[stops] + step)).T
        if index:
            if inclusive:
                indices = np.vstack((starts, stops)).T
            else:
                indices = np.vstack((starts, stops + 1)).T
            return indices
    else:
        from itertools import groupby
        from operator import itemgetter

        if not assume_sorted:
            if not is_sorted(data):
                # data = np.sort(data)  # algorithm assumes sorted list
                raise NotImplementedError(
                    "out-of-core sorting has not been implemented yet..."
                )

        if step is None:
            step = 1

        bdries = []

        if not index:
            for k, g in groupby(enumerate(data), lambda ix: (ix[0] - ix[1])):
                f = itemgetter(1)
                gen = (f(x) for x in g)
                start = next(gen)
                stop = start
                for stop in gen:
                    pass
                bdries.append([start, stop + step])
        else:
            counter = 0
            for k, g in groupby(enumerate(data), lambda ix: (ix[0] - ix[1])):
                f = itemgetter(1)
                gen = (f(x) for x in g)
                _ = next(gen)
                start = counter
                stop = start
                for _ in gen:
                    stop += 1
                if inclusive:
                    bdries.append([start, stop])
                else:
                    bdries.append([start, stop + 1])
                counter = stop + 1

    return np.asarray(bdries)


def get_direction(asa, *, sigma=None):
    """Return epochs during which an animal was running left to right, or right
    to left.

    Parameters
    ----------
    asa : AnalogSignalArray 1D
        AnalogSignalArray containing the 1D position data.
    sigma : float, optional
        Smoothing to apply to position (x) before computing gradient estimate.
        Default is 0.

    Returns
    -------
    l2r, r2l : EpochArrays
        EpochArrays corresponding to left-to-right and right-to-left movement.
    """
    if sigma is None:
        sigma = 0
    if not isinstance(asa, core.AnalogSignalArray):
        raise TypeError("AnalogSignalArray expected!")
    assert asa.n_signals == 1, "1D AnalogSignalArray expected!"

    direction = dxdt_AnalogSignalArray(asa.smooth(sigma=sigma), rectify=False).data
    direction[direction >= 0] = 1
    direction[direction < 0] = -1
    direction = direction.squeeze()

    l2r = get_contiguous_segments(np.argwhere(direction > 0).squeeze(), step=1)
    l2r[:, 1] -= (
        1  # change bounds from [inclusive, exclusive] to [inclusive, inclusive]
    )
    l2r = core.EpochArray(asa.abscissa_vals[l2r])

    r2l = get_contiguous_segments(np.argwhere(direction < 0).squeeze(), step=1)
    r2l[:, 1] -= (
        1  # change bounds from [inclusive, exclusive] to [inclusive, inclusive]
    )
    r2l = core.EpochArray(asa.abscissa_vals[r2l])

    return l2r, r2l


class PrettyBytes(int):
    """Prints number of bytes in a more readable format"""

    def __init__(self, val):
        self.val = val

    def __str__(self):
        if self.val < 1024:
            return "{} bytes".format(self.val)
        elif self.val < 1024**2:
            return "{:.3f} kilobytes".format(self.val / 1024)
        elif self.val < 1024**3:
            return "{:.3f} megabytes".format(self.val / 1024**2)
        elif self.val < 1024**4:
            return "{:.3f} gigabytes".format(self.val / 1024**3)

    def __repr__(self):
        return self.__str__()


class PrettyInt(int):
    """Prints integers in a more readable format"""

    def __init__(self, val):
        self.val = val

    def __str__(self):
        return "{:,}".format(self.val)

    def __repr__(self):
        return "{:,}".format(self.val)


class PrettyDuration(float):
    """Time duration with pretty print.

    Behaves like a float, and can always be cast to a float.
    """

    def __init__(self, seconds):
        self.duration = seconds

    def __str__(self):
        return self.time_string(self.duration)

    def __repr__(self):
        return self.time_string(self.duration)

    @staticmethod
    def to_dhms(seconds):
        """
        Convert seconds into days, hours, minutes, seconds, and milliseconds.

        Parameters
        ----------
        seconds : float
            Time duration in seconds.

        Returns
        -------
        namedtuple
            Named tuple with fields: pos (bool), dd (days), hh (hours),
            mm (minutes), ss (seconds), ms (milliseconds).

        Examples
        --------
        >>> PrettyDuration.to_dhms(3661.5)
        Time(pos=True, dd=0, hh=1, mm=1, ss=1, ms=500.0)
        """
        pos = seconds >= 0
        if not pos:
            seconds = -seconds
        ms = seconds % 1
        ms = round(ms * 10000) / 10
        seconds = floor(seconds)
        m, s = divmod(seconds, 60)
        h, m = divmod(m, 60)
        d, h = divmod(h, 24)
        Time = namedtuple("Time", "pos dd hh mm ss ms")
        time = Time(pos=pos, dd=d, hh=h, mm=m, ss=s, ms=ms)
        return time

    @staticmethod
    def time_string(seconds):
        """
        Return a formatted time string.

        Parameters
        ----------
        seconds : float
            Time duration in seconds.

        Returns
        -------
        str
            Formatted time string (e.g., "1:01:01.5 hours", "30.5 seconds").

        Examples
        --------
        >>> PrettyDuration.time_string(3661.5)
        '1:01:01.5 hours'
        >>> PrettyDuration.time_string(30.5)
        '30.5 seconds'
        """
        if np.isinf(seconds):
            return "inf"
        pos, dd, hh, mm, ss, s = PrettyDuration.to_dhms(seconds)
        if s > 0:
            if mm == 0:
                # in this case, represent milliseconds in terms of
                # seconds (i.e. a decimal)
                sstr = str(s / 1000).lstrip("0")
                if s >= 999.5:
                    ss += 1
                    s = 0
                    sstr = ""
                    # now propagate the carry:
                    if ss == 60:
                        mm += 1
                        ss = 0
                    if mm == 60:
                        hh += 1
                        mm = 0
                    if hh == 24:
                        dd += 1
                        hh = 0
            else:
                # for all other cases, milliseconds will be represented
                # as an integer
                if s >= 999.5:
                    ss += 1
                    s = 0
                    sstr = ""
                    # now propagate the carry:
                    if ss == 60:
                        mm += 1
                        ss = 0
                    if mm == 60:
                        hh += 1
                        mm = 0
                    if hh == 24:
                        dd += 1
                        hh = 0
                else:
                    sstr = ":{:03d}".format(int(s))
        else:
            sstr = ""
        if dd > 0:
            daystr = "{:01d} days ".format(dd)
        else:
            daystr = ""
        if hh > 0:
            timestr = daystr + "{:01d}:{:02d}:{:02d}{} hours".format(hh, mm, ss, sstr)
        elif mm > 0:
            timestr = daystr + "{:01d}:{:02d}{} minutes".format(mm, ss, sstr)
        elif ss > 0:
            timestr = daystr + "{:01d}{} seconds".format(ss, sstr)
        else:
            timestr = daystr + "{} milliseconds".format(s)
        if not pos:
            timestr = "-" + timestr
        return timestr

    def __add__(self, other):
        """
        Add another value to this duration.

        Parameters
        ----------
        other : float or PrettyDuration
            Value to add.

        Returns
        -------
        PrettyDuration
            New duration object.
        """
        return PrettyDuration(self.duration + other)

    def __radd__(self, other):
        """
        Add this duration to another value (right addition).

        Parameters
        ----------
        other : float or PrettyDuration
            Value to add to.

        Returns
        -------
        PrettyDuration
            New duration object.
        """
        return self.__add__(other)

    def __sub__(self, other):
        """
        Subtract another value from this duration.

        Parameters
        ----------
        other : float or PrettyDuration
            Value to subtract.

        Returns
        -------
        PrettyDuration
            New duration object.
        """
        return PrettyDuration(self.duration - other)

    def __rsub__(self, other):
        """
        Subtract this duration from another value (right subtraction).

        Parameters
        ----------
        other : float or PrettyDuration
            Value to subtract from.

        Returns
        -------
        PrettyDuration
            New duration object.
        """
        return other - self.duration

    def __mul__(self, other):
        """
        Multiply this duration by another value.

        Parameters
        ----------
        other : float
            Value to multiply by.

        Returns
        -------
        PrettyDuration
            New duration object.
        """
        return PrettyDuration(self.duration * other)

    def __rmul__(self, other):
        """
        Multiply another value by this duration (right multiplication).

        Parameters
        ----------
        other : float
            Value to multiply.

        Returns
        -------
        PrettyDuration
            New duration object.
        """
        return self.__mul__(other)

    def __truediv__(self, other):
        """
        Divide this duration by another value.

        Parameters
        ----------
        other : float
            Value to divide by.

        Returns
        -------
        PrettyDuration
            New duration object.
        """
        return PrettyDuration(self.duration / other)


def shrinkMatColsTo(mat, numCols):
    """
    Shrink a matrix by reducing the number of columns using interpolation.

    Parameters
    ----------
    mat : np.ndarray
        Input matrix of shape (N, M1).
    numCols : int
        Target number of columns M2, where M2 <= M1.

    Returns
    -------
    np.ndarray
        Resized matrix of shape (N, numCols).

    Examples
    --------
    >>> mat = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    >>> shrinkMatColsTo(mat, 2)
    array([[1.5, 3.5],
           [5.5, 7.5]])

    Notes
    -----
    Uses scipy.ndimage.zoom with order=1 (linear interpolation).
    """
    from scipy.ndimage import zoom

    numCells = mat.shape[0]
    numColsMat = mat.shape[1]
    a = np.zeros((numCells, numCols))
    for row in np.arange(numCells):
        niurou = zoom(input=mat[row, :], zoom=(numCols / numColsMat), order=1)
        a[row, :] = niurou
    return a


def find_threshold_crossing_events(x, threshold, *, mode="above"):
    """Find threshold crossing events. INCLUSIVE

    Parameters
    ----------
    x : numpy array
        Input data
    threshold : float
        The value whose crossing triggers an event
    mode : string, optional in ['above', 'below']; default 'above'
        event triggering above, or below threshold

    Returns
    -------
    eventlist : list
        List containing the indices corresponding to threshold crossings
    eventmax : list
        List containing the maximum value of each event
    """
    from itertools import groupby
    from operator import itemgetter

    if mode == "below":
        cross_threshold = np.where(x <= threshold, 1, 0)
    elif mode == "above":
        cross_threshold = np.where(x >= threshold, 1, 0)
    else:
        raise NotImplementedError(
            "mode {} not understood for find_threshold_crossing_events".format(
                str(mode)
            )
        )
    eventlist = []
    eventmax = []
    for k, v in groupby(enumerate(cross_threshold), key=itemgetter(1)):
        if k:
            v = list(v)
            eventlist.append([v[0][0], v[-1][0]])
            try:
                eventmax.append(x[v[0][0] : (v[-1][0] + 1)].max())
            except Exception:
                print(v, x[v[0][0] : v[-1][0]])
    eventmax = np.asarray(eventmax)
    eventlist = np.asarray(eventlist)
    return eventlist, eventmax


def get_events_boundaries(
    x,
    *,
    PrimaryThreshold=None,
    SecondaryThreshold=None,
    minThresholdLength=None,
    minLength=None,
    maxLength=None,
    ds=None,
    mode="above",
):
    """get event boundaries such that event.max >= PrimaryThreshold
    and the event extent is defined by SecondaryThreshold.

    Note that when PrimaryThreshold==SecondaryThreshold, then this is a
    simple threshold crossing algorithm.

    NB. minLength and maxLength are applied to the SecondaryThreshold
        events, whereas minThresholdLength is applied to the
        PrimaryThreshold events.

    Parameters
    ----------
    x : numpy array
        Input data
    mode : string, optional in ['above', 'below']; default 'above'
        event triggering above, or below threshold
    PrimaryThreshold : float, optional
        If mode=='above', requires that event.max >= PrimaryThreshold
        If mode=='below', requires that event.min <= PrimaryThreshold
    SecondaryThreshold : float, optional
        The value that defines the event extent
    minThresholdLength : float, optional
        Minimum duration for which the PrimaryThreshold is crossed
    minLength : float, optional
        Minimum duration for which the SecondaryThreshold is crossed
    maxLength : float, optional
        Maximum duration for which the SecondaryThreshold is crossed
    ds : float, optional
        Time step of the input data x

    Returns
    -------
    returns bounds, maxes, events
        where bounds <==> SecondaryThreshold to SecondaryThreshold, inclusive
              maxes  <==> maximum value during each event
              events <==> PrimaryThreshold to PrimaryThreshold, inclusive
    """

    # TODO: x must be a numpy array
    # TODO: ds is often used, but we have no default, and no check for when
    #       it is left as None.
    # TODO: the Docstring should equally be improved.

    x = x.squeeze()
    if x.ndim > 1:
        raise TypeError("multidimensional arrays not supported!")

    if PrimaryThreshold is None:  # by default, threshold is 3 SDs above mean of x
        PrimaryThreshold = np.mean(x) + 3 * np.std(x)

    if SecondaryThreshold is None:  # by default, revert back to mean of x
        SecondaryThreshold = np.mean(x)  # + 0*np.std(x)

    events, primary_maxes = find_threshold_crossing_events(
        x=x, threshold=PrimaryThreshold, mode=mode
    )

    # apply minThresholdLength criterion:
    if minThresholdLength is not None and len(events) > 0:
        durations = (events[:, 1] - events[:, 0] + 1) * ds
        events = events[durations >= minThresholdLength]

    if len(events) == 0:
        bounds, maxes, events = [], [], []
        logging.warning("no events satisfied criteria")
        return bounds, maxes, events

    # Find periods where value is > SecondaryThreshold; note that the previous periods should be within these!
    if mode == "above":
        assert SecondaryThreshold <= PrimaryThreshold, (
            "Secondary Threshold by definition should include more data than Primary Threshold"
        )
    elif mode == "below":
        assert SecondaryThreshold >= PrimaryThreshold, (
            "Secondary Threshold by definition should include more data than Primary Threshold"
        )
    else:
        raise NotImplementedError(
            "mode {} not understood for find_threshold_crossing_events".format(
                str(mode)
            )
        )

    bounds, broader_maxes = find_threshold_crossing_events(
        x=x, threshold=SecondaryThreshold, mode=mode
    )

    # Find corresponding big windows for potential events
    #  Specifically, look for closest left edge that is just smaller
    outer_boundary_indices = np.searchsorted(bounds[:, 0], events[:, 0], side="right")
    #  searchsorted finds the index after, so subtract one to get index before
    outer_boundary_indices = outer_boundary_indices - 1

    # Find extended boundaries for events by pairing to larger windows
    #   (Note that there may be repeats if the larger window contains multiple > 3SD sections)
    bounds = bounds[outer_boundary_indices, :]
    maxes = broader_maxes[outer_boundary_indices]

    if minLength is not None and len(events) > 0:
        durations = (bounds[:, 1] - bounds[:, 0] + 1) * ds
        # TODO: refactor [durations <= maxLength] but be careful about edge cases
        bounds = bounds[durations >= minLength]
        maxes = maxes[durations >= minLength]
        events = events[durations >= minLength]

    if maxLength is not None and len(events) > 0:
        durations = (bounds[:, 1] - bounds[:, 0] + 1) * ds
        # TODO: refactor [durations <= maxLength] but be careful about edge cases
        bounds = bounds[durations <= maxLength]
        maxes = maxes[durations <= maxLength]
        events = events[durations <= maxLength]

    if len(events) == 0:
        bounds, maxes, events = [], [], []
        logging.warning("no events satisfied criteria")
        return bounds, maxes, events

    # Now, since all that we care about are the larger windows, so we should get rid of repeats
    _, unique_idx = np.unique(bounds[:, 0], return_index=True)
    bounds = bounds[unique_idx, :]  # SecondaryThreshold to SecondaryThreshold
    maxes = maxes[unique_idx]  # maximum value during event
    events = events[unique_idx, :]  # PrimaryThreshold to PrimaryThreshold

    return bounds, maxes, events


def signal_envelope1D(data, *, sigma=None, fs=None):
    """
    Find the signal envelope using the Hilbert transform (deprecated).

    Parameters
    ----------
    data : numpy array, list, or RegularlySampledAnalogSignalArray
        Input data.
    sigma : float, optional
        Standard deviation of Gaussian smoothing kernel in seconds.
    fs : float, optional
        Sampling rate of the signal.

    Returns
    -------
    out : same type as input
        Signal envelope.

    Notes
    -----
    This function is deprecated. Use `signal_envelope_1d` instead.
    """
    logging.warnings(
        "'signal_envelope1D' is deprecated; use 'signal_envelope_1d' instead!"
    )
    return signal_envelope_1d(data, sigma=sigma, fs=fs)


def signal_envelope_1d(data, *, sigma=None, fs=None):
    """Finds the signal envelope by taking the absolute value
    of the Hilbert transform

    Parameters
    ----------
    data : numpy array, list, or RegularlySampledAnalogSignalArray
        Input data
        If data is a numpy array, it is expected to have shape
        (n_signals, n_samples)
        If data is a list, it is expected to have length n_signals,
        where each sublist has length n_samples, i.e. data is not
        jagged
    sigma : float, optional
        Standard deviation of the Gaussian kernel used to
        smooth the envelope after applying the Hilbert transform.
        Units of seconds. Default is 4 ms
    fs : float, optional
        Sampling rate of the signal

    Returns
    -------
    out : same type as the input object
        An object containing the signal envelope

    TODO: this is not yet epoch-aware!
    UPDATE: this is actually epoch-aware by now!
    """

    if sigma is None:
        sigma = 0.004  # 4 ms standard deviation
    if fs is None:
        if isinstance(data, (np.ndarray, list)):
            raise ValueError("sampling frequency must be specified!")
        elif isinstance(data, core.RegularlySampledAnalogSignalArray):
            fs = data.fs

    if isinstance(data, (np.ndarray, list)):
        data_array = np.array(data)
        n_dims = np.array(data).ndim
        assert n_dims <= 2, "Only 1D signals supported!"
        if n_dims == 1:
            input_data = data_array.reshape((1, data_array.size))
        else:
            input_data = data_array
        n_signals, n_samples = input_data.shape
        # Compute number of samples to compute fast FFTs
        padlen = next_fast_len(n_samples) - n_samples
        # Pad data
        paddeddata = np.hstack((input_data, np.zeros((n_signals, padlen))))
        # Use hilbert transform to get an envelope
        envelope = np.absolute(hilbert(paddeddata, axis=-1))
        # free up memory
        del paddeddata
        # Truncate results back to original length
        envelope = envelope[..., :n_samples]
        if sigma:
            # Smooth envelope with a gaussian (sigma = 4 ms default)
            EnvelopeSmoothingSD = sigma * fs
            smoothed_envelope = gaussian_filter1d(
                envelope, EnvelopeSmoothingSD, mode="constant", axis=-1
            )
            envelope = smoothed_envelope
        if isinstance(data, list):
            envelope = envelope.tolist()
        return envelope
    elif isinstance(data, core.RegularlySampledAnalogSignalArray):
        # Only ASA data of shape (n_signals, n_timepoints) -> 2D currently supported
        assert data.data.ndim == 2
        cum_lengths = np.insert(np.cumsum(data.lengths), 0, 0)

        newasa = data.copy()
        # for segment in data:
        for idx in range(data.n_epochs):
            # print('hilberting epoch {}/{}'.format(idx+1, data.n_epochs))
            segment_data = data._data[:, cum_lengths[idx] : cum_lengths[idx + 1]]
            n_signals, n_samples = segment_data.shape
            # Compute number of samples to compute fast FFTs:
            padlen = next_fast_len(n_samples) - n_samples
            # Pad data
            paddeddata = np.hstack((segment_data, np.zeros((n_signals, padlen))))
            # Use hilbert transform to get an envelope
            envelope = np.absolute(hilbert(paddeddata, axis=-1))
            # free up memory
            del paddeddata
            # Truncate results back to original length
            envelope = envelope[..., :n_samples]
            if sigma:
                # Smooth envelope with a gaussian (sigma = 4 ms default)
                EnvelopeSmoothingSD = sigma * fs
                smoothed_envelope = gaussian_filter1d(
                    envelope, EnvelopeSmoothingSD, mode="constant", axis=-1
                )
                envelope = smoothed_envelope
            newasa._data[:, cum_lengths[idx] : cum_lengths[idx + 1]] = np.atleast_2d(
                envelope
            )
        return newasa


def nextpower(n, base=2.0):
    """Return the next integral power of two greater than the given number.
    Specifically, return m such that
        m >= n
        m == 2**x
    where x is an integer. Use base argument to specify a base other than 2.
    This is useful for ensuring fast FFT sizes.

    From https://gist.github.com/bhawkins/4479607 (Brian Hawkins)
    """
    x = base ** ceil(log(n) / log(base))
    if isinstance(n, np.ndarray):
        return np.asarray(x, dtype=int)
    else:
        return int(x)


def nextfastpower(n):
    """Return the next integral power of small factors greater than the given
    number.  Specifically, return m such that
        m >= n
        m == 2**x * 3**y * 5**z
    where x, y, and z are integers.
    This is useful for ensuring fast FFT sizes.

    From https://gist.github.com/bhawkins/4479607 (Brian Hawkins)

    See also http://scipy.github.io/devdocs/generated/scipy.fftpack.next_fast_len.html
    """
    if n < 7:
        return max(n, 1)

    # x, y, and z are all bounded from above by the formula of nextpower.
    # Compute all possible combinations for powers of 3 and 5.
    # (Not too many for reasonable FFT sizes.)
    def power_series(x, base):
        nmax = int(ceil(log(x) / log(base)))
        return np.logspace(0.0, nmax, num=nmax + 1, base=base)

    n35 = np.outer(power_series(n, 3.0), power_series(n, 5.0))
    n35 = n35[n35 <= n]
    # Lump the powers of 3 and 5 together and solve for the powers of 2.
    n2 = nextpower(n / n35)
    return int(min(n2 * n35))


@numba.njit(cache=True, parallel=True)
def _gaussian_kernel_sums(spikes, offsets, centers, sigmas, truncate):
    n_units = offsets.size - 1
    out = np.zeros((n_units, centers.size))
    for unit in numba.prange(n_units):
        sigma = sigmas[unit]
        reach = truncate * sigma
        for spike in spikes[offsets[unit] : offsets[unit + 1]]:
            lo = np.searchsorted(centers, spike - reach, side="left")
            hi = np.searchsorted(centers, spike + reach, side="right")
            for k in range(lo, hi):
                z = (centers[k] - spike) / sigma
                out[unit, k] += np.exp(-0.5 * z * z)
    return out


def _spikes_by_interval(st, intervals):
    """Sorted spike times of each unit, split by support interval [start, stop)."""
    units = [np.sort(np.asarray(times, dtype=float)) for times in st.data]
    by_interval = []
    for start, stop in intervals:
        by_interval.append(
            [
                times[np.searchsorted(times, start) : np.searchsorted(times, stop)]
                for times in units
            ]
        )
    return by_interval


def kernel_rate(st, *, ds, sigma, truncate=4, edge_correction=True):
    """Estimate firing rates by placing a Gaussian kernel on every spike time.

    Each spike contributes a Gaussian density centered on its exact time, so the
    estimate is non-negative without first rounding spikes into bins. Rates are
    evaluated at the bin centers of ``st.bin(ds=ds)``. Spikes in the original
    support interval can contribute even if they fall beyond its last full bin.

    Parameters
    ----------
    st : SpikeTrainArray
        Spike times. Any :class:`EventArray` is accepted.
    ds : float
        Spacing of the output samples, in the units of the spike times.
    sigma : float or array-like
        Standard deviation of the Gaussian kernel, in the units of the spike
        times. Either one value for all units or one value per unit, e.g. the
        output of :func:`kernel_bandwidth`. A NaN for a unit with fewer than two
        spikes uses ``ds`` as the bandwidth. Units with no spikes have zero rate.
    truncate : float, optional
        Truncate the kernel at this many standard deviations. The truncated
        kernel is renormalized to unit area. Default is 4.
    edge_correction : bool, optional
        If True (default), normalize at each evaluation point by the kernel
        mass inside the original support interval. This corrects boundary bias
        for a locally constant rate without guaranteeing preservation of spike
        count. If False, apply no adjustment for the support boundaries.

    Returns
    -------
    AnalogSignalArray
        One signal per unit, in spikes per unit time (Hz for spike times in
        seconds), sampled every ``ds`` with the support of ``st.bin(ds=ds)``.

    Notes
    -----
    Unlike local polynomial regression smoothers, a kernel rate estimate
    cannot become negative.

    Examples
    --------
    >>> st = nel.SpikeTrainArray([0.1, 0.12, 0.5, 0.9], support=nel.EpochArray([0, 1]))
    >>> rate = nel.utils.kernel_rate(st, ds=0.01, sigma=0.05)

    """
    if not isinstance(st, core.EventArray):
        raise NotImplementedError(f"kernel_rate for {type(st)} is not yet supported!")
    if st.n_series == 0 or st.support.isempty:
        raise ValueError("kernel_rate requires a non-empty spike train")

    try:
        ds = float(ds)
        truncate = float(truncate)
        sigmas = np.broadcast_to(np.asarray(sigma, dtype=float), (st.n_series,)).copy()
    except (TypeError, ValueError):
        raise ValueError(
            "ds and truncate must be scalars, and sigma a scalar or one value per unit"
        )
    for name, value in [("ds", ds), ("truncate", truncate)]:
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    sigmas[np.isnan(sigmas) & (st.n_events < 2)] = ds
    if not np.all(np.isfinite(sigmas)) or np.any(sigmas <= 0):
        raise ValueError("sigma must be positive and finite")

    bst = st.bin(ds=ds)
    if bst.isempty:
        raise ValueError("ds is longer than every support interval")
    centers = bst.bin_centers
    rates = np.zeros((st.n_series, centers.size))
    kernel_mass = erf(truncate / np.sqrt(2))
    widths = sigmas[:, np.newaxis]
    intervals = st.support.data
    original_intervals = iter(zip(intervals, _spikes_by_interval(st, intervals)))
    for (binned_start, binned_stop), (first, last) in zip(
        bst.support.data, bst.binned_support
    ):
        (start, stop), spikes = next(original_intervals)
        # Binning skips epochs with no full bin and starts each grid at its epoch onset.
        while start != binned_start or stop < binned_stop:
            (start, stop), spikes = next(original_intervals)
        if not any(times.size for times in spikes):
            continue
        grid = centers[first : last + 1]
        offsets = np.r_[0, np.cumsum([times.size for times in spikes])]
        sums = _gaussian_kernel_sums(
            np.concatenate(spikes), offsets, grid, sigmas, truncate
        )
        rate = sums / (np.sqrt(2 * np.pi) * widths * kernel_mass)
        if edge_correction:
            upper = np.minimum((stop - grid) / widths, truncate)
            lower = np.maximum((start - grid) / widths, -truncate)
            rate *= kernel_mass / (ndtr(upper) - ndtr(lower))
        rates[:, first : last + 1] = rate

    return core.AnalogSignalArray(
        rates,
        abscissa_vals=centers,
        fs=1 / ds,
        support=bst.support,
        labels=st.series_labels,
        ordinate=core.AnalogSignalArrayOrdinate(
            base_unit="Hz", labelstring="firing rate ({})"
        ),
    )


# A power of two ensures next_fast_len cannot round an eligible grid past it.
_MAX_BANDWIDTH_FFT_SIZE = 2**18
_DIRECT_BANDWIDTH_MAX_SPIKES = 32


def _direct_bandwidth_cost(spikes, candidates):
    """Evaluate all ordered spike pairs for a small interval."""
    lags = spikes[:, np.newaxis] - spikes
    cost = np.empty_like(candidates)
    for index, width in enumerate(candidates):
        with np.errstate(over="ignore"):
            squared_lags = (lags / width) ** 2
        both = np.exp(-squared_lags / 4).sum() / np.sqrt(2)
        cross = np.exp(-squared_lags / 2).sum() - spikes.size
        cost[index] = (both - 2 * cross) / np.sqrt(2 * np.pi) / width
    return cost


@numba.njit(cache=True)
def _weighted_histogram_pairs(bins, counts, weights):
    """Sum the kernel weights over ordered pairs of occupied bins."""
    total = 0.0
    for i in range(bins.size):
        count = float(counts[i])
        total += count * count * weights[0]
        for j in range(i + 1, bins.size):
            lag = bins[j] - bins[i]
            if lag >= weights.size:
                break
            total += 2 * count * counts[j] * weights[lag]
    return total


def _sparse_histogram_bandwidth_cost(spikes, candidates):
    """Use only occupied bins when a dense FFT would exceed the size limit."""
    bins_per_width = 5
    # Beyond eight standard deviations of the broader overlap kernel, the
    # weights are negligible. The lookup stays small for every candidate.
    radius = int(np.ceil(8 * np.sqrt(2) * bins_per_width))
    squared_lags = (np.arange(radius + 1) / bins_per_width) ** 2
    weights = np.exp(-squared_lags / 4) / np.sqrt(2) - 2 * np.exp(-squared_lags / 2)
    gaps = np.diff(spikes)
    cost = np.empty_like(candidates)
    for index, width in enumerate(candidates):
        # Cap gaps beyond the lookup radius. This keeps bin coordinates
        # representable even for tiny widths in long recordings.
        with np.errstate(over="ignore"):
            steps = np.minimum(gaps / width * bins_per_width, radius + 2)
        bins = np.floor(np.r_[0.0, np.cumsum(steps)]).astype(np.int64)
        occupied, counts = np.unique(bins, return_counts=True)
        pairs = _weighted_histogram_pairs(occupied, counts, weights)
        # The cross term excludes each spike's contribution to itself.
        cost[index] = (pairs + 2 * spikes.size) / np.sqrt(2 * np.pi) / width
    return cost


def _fft_bandwidth_cost(spikes, start, n_bins, n_fft, candidates, bin_width):
    """Approximate all candidate costs with one FFT of a fine histogram."""
    bins = np.minimum(((spikes - start) / bin_width).astype(int), n_bins - 1)
    counts = np.bincount(bins, minlength=n_bins).astype(float)
    power = np.abs(np.fft.rfft(counts, n_fft)) ** 2
    power[1:] *= 2  # one-sided spectrum
    if n_fft % 2 == 0:
        power[-1] /= 2
    frequencies = np.arange(power.size) / (n_fft * bin_width)
    cost = 2 * spikes.size / np.sqrt(2 * np.pi) / candidates
    for index, width in enumerate(candidates):
        n_keep = np.searchsorted(frequencies, 1.3 / width)
        gain = np.exp(-2 * (np.pi * width * frequencies[:n_keep]) ** 2)
        cost[index] += power[:n_keep] @ (gain * gain - 2 * gain) / (n_fft * bin_width)
    return cost


def _bandwidth_cost(spikes_by_interval, intervals, candidates, bin_width):
    """Evaluate the Shimazaki-Shinomoto objective within support intervals."""
    cost = np.zeros_like(candidates)
    for spikes, (start, stop) in zip(spikes_by_interval, intervals):
        if spikes.size == 0:
            continue
        if spikes.size <= _DIRECT_BANDWIDTH_MAX_SPIKES:
            cost += _direct_bandwidth_cost(spikes, candidates)
            continue

        # Check both the histogram and the padding before allocating either.
        with np.errstate(over="ignore", divide="ignore"):
            n_bins = np.ceil((stop - start) / bin_width)
            padding = np.ceil((candidates[-1] / bin_width) * 5 * np.sqrt(2))
        if n_bins + padding <= _MAX_BANDWIDTH_FFT_SIZE:
            n_bins = max(1, int(n_bins))
            n_fft = next_fast_len(n_bins + int(padding))
            cost += _fft_bandwidth_cost(
                spikes, start, n_bins, n_fft, candidates, bin_width
            )
        else:
            cost += _sparse_histogram_bandwidth_cost(spikes, candidates)
    return cost


def kernel_bandwidth(st, *, candidates=None):
    """Choose a Gaussian kernel bandwidth for each unit from its spike times.

    For each unit, the bandwidth is the candidate that minimizes Shimazaki and
    Shinomoto's (2010) estimate of the integrated squared error between the
    kernel rate estimate and the unknown underlying rate, assuming spikes from
    a Poisson process. Only the spike times are used, so the bandwidth is chosen
    without a hand-tuned smoothing parameter. Pairs of spikes from different
    support intervals are ignored.

    Parameters
    ----------
    st : SpikeTrainArray
        Spike times. Any :class:`EventArray` is accepted.
    candidates : array-like, optional
        Bandwidths to compare, in the units of the spike times. By default, 100
        log-spaced values from a tenth of the unit's mean inter-spike interval
        to a quarter of the longest support interval.

    Returns
    -------
    np.ndarray
        One bandwidth per unit, suitable as ``sigma`` for :func:`kernel_rate`.
        NaN for units with fewer than two spikes. When passed to
        :func:`kernel_rate`, these units use the output spacing as a fallback.

    Notes
    -----
    The objective scores full Gaussian kernels without edge correction.
    `kernel_rate` truncates kernels and applies edge correction by default, so
    its fitted rate near a boundary can favor a different width.

    Small spike sets use direct pairwise sums. Other sets use a fine histogram
    with bins one fifth of the smallest candidate width when the padded FFT
    fits the allocation limit. Larger grids use only the occupied bins, at a
    bin width of one fifth of each candidate bandwidth.

    References
    ----------
    Shimazaki, H. & Shinomoto, S. (2010). Kernel bandwidth optimization in spike
    rate estimation. Journal of Computational Neuroscience, 29, 171-182.

    Examples
    --------
    >>> sigma = nel.utils.kernel_bandwidth(st)
    >>> rate = nel.utils.kernel_rate(st, ds=0.01, sigma=sigma)

    """
    if not isinstance(st, core.EventArray):
        raise NotImplementedError(
            f"kernel_bandwidth for {type(st)} is not yet supported!"
        )
    if st.n_series == 0 or st.support.isempty:
        raise ValueError("kernel_bandwidth requires a non-empty spike train")
    if candidates is not None:
        candidates = np.sort(np.asarray(candidates, dtype=float).ravel())
        if candidates.size == 0 or not np.all(np.isfinite(candidates)):
            raise ValueError("candidates must be a non-empty array of finite values")
        if candidates[0] <= 0:
            raise ValueError("candidates must be positive")

    intervals = st.support.data
    spikes_by_interval = _spikes_by_interval(st, intervals)
    bandwidths = np.full(st.n_series, np.nan)
    for unit in range(st.n_series):
        unit_spikes = [spikes[unit] for spikes in spikes_by_interval]
        n_spikes = sum(spikes.size for spikes in unit_spikes)
        if n_spikes < 2:
            continue
        widths = candidates
        if widths is None:
            mean_isi = st.support.duration / n_spikes
            longest = np.max(intervals[:, 1] - intervals[:, 0])
            widths = np.geomspace(mean_isi / 10, max(longest / 4, mean_isi), 100)
        cost = _bandwidth_cost(unit_spikes, intervals, widths, widths[0] / 5)
        bandwidths[unit] = widths[np.argmin(cost)]
    return bandwidths


@keyword_deprecation(replace_x_with_y={"bw": "truncate"})
def gaussian_filter(
    obj,
    *,
    fs=None,
    sigma=None,
    truncate=None,
    inplace=False,
    mode=None,
    cval=None,
    within_intervals=False,
):
    """Smooths with a Gaussian kernel.

    Smoothing is applied along the abscissa, and the same smoothing is applied to each
    signal in the RegularlySampledAnalogSignalArray, or to each unit in a BinnedSpikeTrainArray.

    Smoothing is applied ACROSS intervals, but smoothing WITHIN intervals is also supported.

    Parameters
    ----------
    obj : RegularlySampledAnalogSignalArray or BinnedSpikeTrainArray.
    fs : float, optional
        Sampling rate (in obj.base_unit^-1) of obj. If not provided, it will
        be inferred.
    sigma : float, optional
        Standard deviation of Gaussian kernel, in obj.base_units. Default is 0.05
        (50 ms if base_unit=seconds).
    truncate : float, optional
        Bandwidth outside of which the filter value will be zero. Default is 4.0.
    inplace : bool
        If True the data will be replaced with the smoothed data.
        Default is False.
    mode : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'}, optional
        The mode parameter determines how the array borders are handled,
        where cval is the value when mode is equal to 'constant'. Default is
        'reflect'.
    cval : scalar, optional
        Value to fill past edges of input if mode is 'constant'. Default is 0.0.
    within_intervals : boolean, optional
        If True, then smooth within each epoch. Otherwise smooth across epochs.
        Default is False.
        Note that when mode = 'wrap', then smoothing within epochs aren't affected
        by wrapping.

    Returns
    -------
    out : same type as obj
        An object with smoothed data is returned.

    """
    if sigma is None:
        sigma = 0.05
    if truncate is None:
        truncate = 4
    if mode is None:
        mode = "reflect"
    if cval is None:
        cval = 0.0

    if not inplace:
        out = copy.deepcopy(obj)
    else:
        out = obj

    if isinstance(out, core.RegularlySampledAnalogSignalArray) or isinstance(
        out, core._analogsignalarray.PositionArray
    ):
        if fs is None:
            fs = out.fs
        if fs is None:
            raise ValueError(
                "fs must either be specified, or must be contained in the {}!".format(
                    out.type_name
                )
            )
    elif isinstance(out, core.BinnedEventArray) or isinstance(
        out, core._valeventarray.BinnedValueEventArray
    ):
        bst = out
        if fs is None:
            fs = 1 / bst.ds
        if fs is None:
            raise ValueError(
                "fs must either be specified, or must be contained in the {}!".format(
                    out.type_name
                )
            )
    else:
        raise NotImplementedError(
            "gaussian_filter for {} is not yet supported!".format(str(type(out)))
        )

    sigma = sigma * fs

    if not within_intervals:
        # see https://stackoverflow.com/questions/18697532/gaussian-filtering-a-image-with-nan-in-python
        # (1) if smoothing across intervals, we work on a merged support
        # (2) build abscissa_vals, including existing ones, and out-of-support ones
        # (3) to smooth U, build auxiliary arrays V and W, with (V=U).nan=0, and (W=1).nan=0
        # (4) Z = smooth(V)/smooth(W)
        # (5) only keep original support, and original abscissa_vals

        if isinstance(
            out,
            (
                core.RegularlySampledAnalogSignalArray,
                core.BinnedEventArray,
                core._analogsignalarray.PositionArray,
                core._valeventarray.BinnedValueEventArray,
            ),
        ):
            support = out._abscissa.support.merge()
            if not support.domain.is_finite:
                support.domain = (
                    support.start,
                    support.stop,
                )  # TODO: #FIXME might come from abscissa definition, and not from support

            missing_abscissa_vals = []
            for interval in ~support:
                missing_vals = frange(interval.start, interval.stop, 1 / fs)
                missing_abscissa_vals.extend(missing_vals)

            if isinstance(
                out,
                (
                    core.RegularlySampledAnalogSignalArray,
                    core._analogsignalarray.PositionArray,
                ),
            ):
                n_signals = out.n_signals
                n_samples = out.n_samples
                V = np.zeros((n_signals, n_samples + len(missing_abscissa_vals)))
                W = np.ones(V.shape)
                all_abscissa_vals = np.sort(
                    np.append(out._abscissa_vals, missing_abscissa_vals)
                )
                data_idx = np.searchsorted(all_abscissa_vals, out._abscissa_vals)
                missing_idx = np.searchsorted(all_abscissa_vals, missing_abscissa_vals)
                V[:, data_idx] = out.data
                W[:, missing_idx] = 0

                VV = scipy_gaussian_filter(
                    V, sigma=(0, sigma), truncate=truncate, mode=mode, cval=cval
                )
                WW = scipy_gaussian_filter(
                    W, sigma=(0, sigma), truncate=truncate, mode=mode, cval=cval
                )

                Z = VV[:, data_idx] / WW[:, data_idx]
                out._data = Z
            elif isinstance(
                out, (core.BinnedEventArray, core._valeventarray.BinnedValueEventArray)
            ):
                n_signals = out.n_series
                n_samples = out.n_bins
                if out.data.ndim == 2:
                    # (n_series, n_bins) - legacy BinnedEventArray
                    V = np.zeros((n_signals, n_samples + len(missing_abscissa_vals)))
                    W = np.ones(V.shape)
                    all_abscissa_vals = np.sort(
                        np.append(out._abscissa_vals, missing_abscissa_vals)
                    )
                    data_idx = np.searchsorted(all_abscissa_vals, out._abscissa_vals)
                    missing_idx = np.searchsorted(
                        all_abscissa_vals, missing_abscissa_vals
                    )
                    V[:, data_idx] = out.data
                    W[:, missing_idx] = 0

                    VV = scipy_gaussian_filter(
                        V, sigma=(0, sigma), truncate=truncate, mode=mode, cval=cval
                    )
                    WW = scipy_gaussian_filter(
                        W, sigma=(0, sigma), truncate=truncate, mode=mode, cval=cval
                    )

                    Z = VV[:, data_idx] / WW[:, data_idx]
                    out._data = Z
                elif out.data.ndim == 3:
                    # (n_series, n_bins, n_values) - BinnedValueEventArray
                    n_values = out.data.shape[2]
                    V = np.zeros(
                        (n_signals, n_samples + len(missing_abscissa_vals), n_values)
                    )
                    W = np.ones(V.shape)
                    all_abscissa_vals = np.sort(
                        np.append(out._abscissa_vals, missing_abscissa_vals)
                    )
                    data_idx = np.searchsorted(all_abscissa_vals, out._abscissa_vals)
                    missing_idx = np.searchsorted(
                        all_abscissa_vals, missing_abscissa_vals
                    )
                    V[:, data_idx, :] = out.data
                    W[:, missing_idx, :] = 0
                    VV = np.empty_like(V)
                    WW = np.empty_like(W)
                    for v in range(n_values):
                        VV[..., v] = scipy_gaussian_filter(
                            V[..., v],
                            sigma=(0, sigma),
                            truncate=truncate,
                            mode=mode,
                            cval=cval,
                        )
                        WW[..., v] = scipy_gaussian_filter(
                            W[..., v],
                            sigma=(0, sigma),
                            truncate=truncate,
                            mode=mode,
                            cval=cval,
                        )
                    Z = VV[:, data_idx, :] / WW[:, data_idx, :]
                    out._data = Z
                else:
                    raise ValueError(
                        "Unsupported data shape for BinnedValueEventArray: {}".format(
                            out.data.shape
                        )
                    )
        else:
            raise NotImplementedError(
                "gaussian_filter across intervals for {} is not yet supported!".format(
                    str(type(out))
                )
            )
    else:  # within intervals:
        cum_lengths = np.insert(np.cumsum(out.lengths), 0, 0)
        out._data = out._data.astype(float)

        if isinstance(out, core.RegularlySampledAnalogSignalArray):
            # now smooth each interval separately
            for idx in range(out.n_intervals):
                out._data[:, cum_lengths[idx] : cum_lengths[idx + 1]] = (
                    scipy_gaussian_filter(
                        out._data[:, cum_lengths[idx] : cum_lengths[idx + 1]],
                        sigma=(0, sigma),
                        truncate=truncate,
                    )
                )
        elif isinstance(out, core.BinnedSpikeTrainArray):
            # now smooth each interval separately
            for idx in range(out.n_epochs):
                out._data[:, cum_lengths[idx] : cum_lengths[idx + 1]] = (
                    scipy_gaussian_filter(
                        out._data[:, cum_lengths[idx] : cum_lengths[idx + 1]],
                        sigma=(0, sigma),
                        truncate=truncate,
                    )
                )
                # out._data[:,cum_lengths[idx]:cum_lengths[idx+1]] = self._smooth_array(out._data[:,cum_lengths[idx]:cum_lengths[idx+1]], w=w)
        elif isinstance(out, core._valeventarray.BinnedValueEventArray):
            # now smooth each interval separately for each value type
            if out.data.ndim == 3:
                for idx in range(out.n_intervals):
                    for v in range(out.data.shape[2]):
                        out._data[:, cum_lengths[idx] : cum_lengths[idx + 1], v] = (
                            scipy_gaussian_filter(
                                out._data[
                                    :, cum_lengths[idx] : cum_lengths[idx + 1], v
                                ],
                                sigma=(0, sigma),
                                truncate=truncate,
                            )
                        )
            else:
                # fallback to 2D smoothing (shouldn't happen for BinnedValueEventArray, but for safety)
                for idx in range(out.n_intervals):
                    out._data[:, cum_lengths[idx] : cum_lengths[idx + 1]] = (
                        scipy_gaussian_filter(
                            out._data[:, cum_lengths[idx] : cum_lengths[idx + 1]],
                            sigma=(0, sigma),
                            truncate=truncate,
                        )
                    )

    return out


def _round_half_up(value):
    """Round a non-negative scalar with MATLAB's half-up convention."""
    return int(np.floor(value + 0.5))


@numba.njit(cache=True, parallel=True)
def _running_line_kernel(data, window_samples, step_samples):
    n_signals, n_samples = data.shape
    w = window_samples
    # Windows start every step_samples, plus one final window ending at the last sample.
    n_grid = (n_samples - w) // step_samples + 1
    final_start = n_samples - w
    has_final = (n_grid - 1) * step_samples != final_start
    n_windows = n_grid + 1 if has_final else n_grid

    center = (w + 1) / 2.0
    half = w / 2.0
    centered = np.empty(w)
    weights = np.empty(w)
    position_ss = 0.0
    for j in range(w):
        centered[j] = j + 1 - center
        position_ss += centered[j] * centered[j]
        # Chronux uses a tricube taper to blend adjacent unweighted line fits.
        weights[j] = (1.0 - abs((j + 1 - half) / half) ** 3) ** 3

    means = np.empty((n_signals, n_windows), dtype=data.dtype)
    slopes = np.empty((n_signals, n_windows), dtype=data.dtype)
    for k in numba.prange(n_windows):
        start = final_start if k == n_grid else k * step_samples
        for i in range(n_signals):
            total = 0.0
            moment = 0.0
            for j in range(w):
                value = data[i, start + j]
                total += value
                moment += value * centered[j]
            means[i, k] = total / w
            slopes[i, k] = moment / position_ss

    # Each sample gathers the fits covering it, so samples can run in parallel.
    out = np.empty_like(data)
    for t in numba.prange(n_samples):
        k_hi = min(t // step_samples, n_grid - 1)
        first = t - w + 1
        k_lo = 0 if first <= 0 else (first + step_samples - 1) // step_samples
        for i in range(n_signals):
            blended = 0.0
            normalization = 0.0
            last_fit = 0.0
            for k in range(k_lo, k_hi + 1):
                offset = t - k * step_samples
                last_fit = means[i, k] + slopes[i, k] * centered[offset]
                blended += last_fit * weights[offset]
                normalization += weights[offset]
            if has_final and t >= final_start:
                offset = t - final_start
                last_fit = means[i, n_grid] + slopes[i, n_grid] * centered[offset]
                blended += last_fit * weights[offset]
                normalization += weights[offset]
            # The final sample is covered only at zero taper weight; use its fit.
            out[i, t] = blended / normalization if normalization > 0 else last_fit
    return out


def _running_line(data, window_samples, step_samples):
    """Apply Chronux-style running-line smoothing to one continuous segment."""
    data = np.ascontiguousarray(data, dtype=np.result_type(data.dtype, float))
    return _running_line_kernel(data, min(window_samples, data.shape[1]), step_samples)


def _smoothing_interval_indices(obj):
    """Find the data slice for each support interval from sample timestamps."""
    times = obj.abscissa_vals
    starts, stops = obj.support.data.T
    first = np.searchsorted(times, starts)
    # Analog restriction retains samples at the stop with a small tolerance.
    last = np.searchsorted(times, stops + 1e-10, side="right")
    # Give a shared boundary sample to the interval that starts there.
    np.minimum(last[:-1], first[1:], out=last[:-1], where=stops[:-1] <= starts[1:])
    return zip(first, last)


def locsmooth(obj, *, window, step=None, inplace=False):
    """Smooth a regularly sampled signal with Chronux-style running-line fits.

    This is a nelpy-native implementation of Chronux's ``locsmooth`` routine.
    A line is fit to each fixed-width, overlapping window and adjacent fits are
    blended with a tricube taper. Unlike Gaussian smoothing, local linear fits
    preserve linear trends at the boundaries of each support interval.

    Parameters
    ----------
    obj : RegularlySampledAnalogSignalArray
        Signal to smooth. Each support interval is smoothed independently, so
        data are never fit across a gap in support.
    window : float
        Width of each local fitting window in ``obj.base_unit``.
    step : float, optional
        Separation between consecutive fitting windows in ``obj.base_unit``.
        Defaults to half ``window``, matching Chronux.
    inplace : bool, optional
        If True, replace ``obj`` data and return it. Otherwise, return a copy.
        Default is False.

    Returns
    -------
    RegularlySampledAnalogSignalArray
        The smoothed signal, with the same type, sampling rate, timestamps, and
        support as ``obj``.

    Warnings
    --------
    Do not use ``locsmooth`` to estimate firing rates from binned spike counts.
    A line fit around an isolated spike overshoots on either side of it, so the
    result can contain negative firing rates. Use a non-negative Gaussian kernel rate estimate on
    the spike times instead.

    Notes
    -----
    ``window`` and ``step`` are converted to samples using MATLAB's half-up
    rounding convention. A requested window longer than a support interval is
    reduced to that interval's length, yielding one global linear fit there.
    At least two samples are required per support interval.

    The original Chronux implementation has an uncovered final sample and
    fails for its documented full-length default window. This implementation
    retains the running-line estimator while fitting a final window ending at
    the support boundary.

    The fits run in a numba-compiled kernel that is parallelized across
    windows and samples. The first call in a new environment compiles the
    kernel (cached on disk afterwards). Use ``numba.set_num_threads`` to limit
    the number of threads.

    Examples
    --------
    >>> asa = nel.AnalogSignalArray([0, 1, 4, 3, 4, 7], fs=10)
    >>> smoothed = nel.utils.locsmooth(asa, window=0.4)

    """
    if not isinstance(obj, core.RegularlySampledAnalogSignalArray):
        raise NotImplementedError(f"locsmooth for {type(obj)} is not yet supported!")
    if obj.isempty:
        raise ValueError("locsmooth requires at least two samples per support interval")
    if obj.fs is None:
        raise ValueError("obj must have a sampling rate for locsmooth")

    try:
        window = float(window)
    except (TypeError, ValueError):
        raise TypeError("window must be a positive scalar")
    if not np.isfinite(window) or window <= 0:
        raise ValueError("window must be a positive finite scalar")

    if step is None:
        step = window / 2
    try:
        step = float(step)
    except (TypeError, ValueError):
        raise TypeError("step must be a positive scalar")
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step must be a positive finite scalar")

    window_samples = _round_half_up(window * obj.fs)
    step_samples = _round_half_up(step * obj.fs)
    if window_samples < 2:
        raise ValueError("window must contain at least two samples")
    if step_samples < 1:
        raise ValueError("step must contain at least one sample")
    if step_samples >= window_samples:
        raise ValueError("step must be shorter than window")
    if not np.isfinite(obj.data).all():
        raise ValueError("locsmooth does not support NaN or infinite samples")

    out = obj if inplace else obj.copy()
    smoothed = np.empty(out.data.shape, dtype=np.result_type(out.data.dtype, float))
    for start, stop in _smoothing_interval_indices(out):
        if stop - start < 2:
            raise ValueError(
                "locsmooth requires at least two samples per support interval"
            )
        smoothed[:, start:stop] = _running_line(
            out.data[:, start:stop], window_samples, step_samples
        )
    out.data = smoothed
    return out


def savgol_filter(obj, *, window, polyorder=2, deriv=0, inplace=False):
    """Smooth or differentiate a regularly sampled signal with a Savitzky-Golay filter.

    A polynomial of degree ``polyorder`` is least-squares fit to a centered
    window around every sample, and the fitted value (or its ``deriv``-th
    derivative) at the window center is returned. This applies
    :func:`scipy.signal.savgol_filter` to each support interval separately, so
    no window ever spans a gap in support.

    Parameters
    ----------
    obj : RegularlySampledAnalogSignalArray
        Signal to filter. Each support interval is filtered independently.
    window : float
        Width of the fitting window in ``obj.base_unit``.
    polyorder : int, optional
        Degree of the fitted polynomial. Must be smaller than the window
        length in samples. Default is 2.
    deriv : int, optional
        Order of the derivative to return, at most ``polyorder``. Derivatives
        are per ``obj.base_unit``, e.g. ``deriv=1`` on positions in cm sampled
        in seconds returns cm/s. Default is 0 (smoothing only).
    inplace : bool, optional
        If True, replace ``obj`` data and return it. Otherwise, return a copy.
        Default is False.

    Returns
    -------
    RegularlySampledAnalogSignalArray
        The filtered signal, with the same type, sampling rate, timestamps, and
        support as ``obj``.

    Warnings
    --------
    Do not use ``savgol_filter`` to estimate firing rates from binned spike
    counts. For ``polyorder >= 2`` the filter has negative weights, so the result
    can contain negative firing rates around isolated spikes. Use a
    non-negative Gaussian kernel rate estimate on the spike times instead.

    Notes
    -----
    ``window`` is converted to samples with half-up rounding and, if the
    result is even, increased by one so that every window is centered on a
    sample. A window longer than a support interval is reduced to the largest
    odd number of samples that fits in it.

    Samples within half a window of a support boundary are evaluated from the
    polynomial fit to the first or last full window of the interval
    (SciPy's ``mode="interp"``), so no padding beyond the support is assumed.

    Complex signals are filtered as separate real and imaginary parts.

    Examples
    --------
    >>> asa = nel.AnalogSignalArray([0, 1, 4, 3, 4, 7, 6, 9], fs=10)
    >>> smoothed = nel.utils.savgol_filter(asa, window=0.5, polyorder=2)
    >>> slope = nel.utils.savgol_filter(asa, window=0.5, polyorder=2, deriv=1)

    """
    if not isinstance(obj, core.RegularlySampledAnalogSignalArray):
        raise NotImplementedError(
            f"savgol_filter for {type(obj)} is not yet supported!"
        )
    if obj.isempty:
        raise ValueError("savgol_filter requires a non-empty signal")
    if obj.fs is None:
        raise ValueError("obj must have a sampling rate for savgol_filter")

    try:
        window = float(window)
    except (TypeError, ValueError):
        raise TypeError("window must be a positive scalar")
    if not np.isfinite(window) or window <= 0:
        raise ValueError("window must be a positive finite scalar")

    try:
        polyorder = operator.index(polyorder)
        deriv = operator.index(deriv)
    except TypeError:
        raise TypeError("polyorder and deriv must be integers")
    if polyorder < 0 or deriv < 0:
        raise ValueError("polyorder and deriv must be non-negative")
    if deriv > polyorder:
        raise ValueError("deriv must not exceed polyorder")

    window_samples = _round_half_up(window * obj.fs)
    if window_samples % 2 == 0:
        window_samples += 1
    if window_samples <= polyorder:
        raise ValueError("window must contain more samples than polyorder")
    if not np.isfinite(obj.data).all():
        raise ValueError("savgol_filter does not support NaN or infinite samples")

    def _filter(data, window_length):
        return scipy_savgol_filter(
            data,
            window_length,
            polyorder,
            deriv=deriv,
            delta=1 / obj.fs,
            axis=-1,
            mode="interp",
        )

    out = obj if inplace else obj.copy()
    filtered = np.empty(out.data.shape, dtype=np.result_type(out.data.dtype, float))
    for start, stop in _smoothing_interval_indices(out):
        n_samples = stop - start
        largest_odd = n_samples if n_samples % 2 else n_samples - 1
        window_length = min(window_samples, largest_odd)
        if window_length <= polyorder:
            raise ValueError(
                "each support interval must contain more samples than polyorder"
            )
        segment = out.data[:, start:stop]
        if np.iscomplexobj(segment):
            real = _filter(segment.real, window_length)
            imag = _filter(segment.imag, window_length)
            filtered[:, start:stop] = real + 1j * imag
        else:
            filtered[:, start:stop] = _filter(segment, window_length)
    out.data = filtered
    return out


@keyword_deprecation(replace_x_with_y={"bw": "truncate"})
def ddt_asa(
    asa, *, fs=None, smooth=False, rectify=True, sigma=None, truncate=None, norm=False
):
    """Numerical differentiation of a regularly sampled AnalogSignalArray.

    Optionally also smooths result with a Gaussian kernel.

    Smoothing is applied in time, and the same smoothing is applied to each
    signal in the AnalogSignalArray.

    Differentiation, (and if requested, smoothing) is applied within each epoch.

    Parameters
    ----------
    asa : nelpy.RegularlySampledAnalogSignalArray
        Input object.
    fs : float, optional
        Sampling rate (in Hz) of input RSASA. If not provided, it will be obtained
        from asa.fs.
    smooth : bool, optional
        If true, result will be smoothed. Default is False
    rectify : bool, optional
        If True, absolute value of derivative is computed. Default is True.
    sigma : float, optional
        Standard deviation of Gaussian kernel, in seconds. Default is 0.05
        (50 ms).
    truncate : float, optional
        Bandwidth outside of which the filter value will be zero. Default is 4.0
    norm: boolean, optional
        If True, then apply the L2 norm to the result.
    Returns
    -------
    out : nelpy.RegularlySampledAnalogSignalArray
        A RegularlySampledAnalogSignalArray with derivative data (in units
        per second) is returned.

    Notes
    -----
    Central differences are used here.
    """

    if not (
        isinstance(asa, core.RegularlySampledAnalogSignalArray)
        or isinstance(asa, core._analogsignalarray.PositionArray)
    ):
        raise TypeError("Input object must be a RegularlySampledAnalogSignalArray!")
    if fs is None:
        fs = asa.fs
    if sigma is None:
        sigma = 0.05  # 50 ms default

    out = asa.copy()
    cum_lengths = np.insert(np.cumsum(asa.lengths), 0, 0)

    # ensure that datatype is float
    # TODO: this will break complex data
    out._data = out.data.astype(float)

    # now obtain the derivative for each epoch separately
    for idx in range(asa.n_epochs):
        # if 1D:
        if asa.n_signals == 1:
            if (cum_lengths[idx + 1] - cum_lengths[idx]) < 2:
                # only single sample
                out._data[[0], cum_lengths[idx] : cum_lengths[idx + 1]] = 0
            else:
                out._data[[0], cum_lengths[idx] : cum_lengths[idx + 1]] = np.gradient(
                    asa._data[[0], cum_lengths[idx] : cum_lengths[idx + 1]], axis=1
                )
        else:
            if (cum_lengths[idx + 1] - cum_lengths[idx]) < 2:
                # only single sample
                out._data[:, cum_lengths[idx] : cum_lengths[idx + 1]] = 0
            else:
                out._data[:, cum_lengths[idx] : cum_lengths[idx + 1]] = np.gradient(
                    asa._data[:, cum_lengths[idx] : cum_lengths[idx + 1]], axis=1
                )

    out._data = out._data * fs

    if norm:
        out._data = np.atleast_2d(np.linalg.norm(out._data, axis=0))

    if rectify:
        out._data = np.abs(out._data)

    if smooth:
        out = gaussian_filter(out, fs=fs, sigma=sigma, truncate=truncate)

    return out


@keyword_deprecation(replace_x_with_y={"bw": "truncate"})
def dxdt_AnalogSignalArray(
    asa, *, fs=None, smooth=False, rectify=True, sigma=None, truncate=None
):
    """Numerical differentiation of a regularly sampled AnalogSignalArray.

    Optionally also smooths result with a Gaussian kernel.

    Smoothing is applied in time, and the same smoothing is applied to each
    signal in the AnalogSignalArray.

    Differentiation, (and if requested, smoothing) is applied within each epoch.

    Parameters
    ----------
    asa : AnalogSignalArray
    fs : float, optional
        Sampling rate (in Hz) of AnalogSignalArray. If not provided, it will
        be obtained from asa.fs
    smooth : bool, optional
        If true, result will be smoothed. Default is False
    rectify : bool, optional
        If True, absolute value of derivative is computed. Default is True.
    sigma : float, optional
        Standard deviation of Gaussian kernel, in seconds. Default is 0.05
        (50 ms).
    truncate : float, optional
        Bandwidth outside of which the filter value will be zero. Default is 4.0

    Returns
    -------
    out : AnalogSignalArray
        An AnalogSignalArray with derivative data (in units per second) is returned.
    """

    raise DeprecationWarning("use ddt_asa instead!")

    if fs is None:
        fs = asa.fs
    if fs is None:
        raise ValueError(
            "fs must either be specified, or must be contained in the AnalogSignalArray!"
        )
    if sigma is None:
        sigma = 0.05  # 50 ms default

    out = copy.deepcopy(asa)
    cum_lengths = np.insert(np.cumsum(asa.lengths), 0, 0)

    # ensure that datatype is float
    out._data = out.data.astype(float)

    if asa.n_signals == 2:
        out._data = out._data[[0], :]

    # now obtain the derivative for each epoch separately
    for idx in range(asa.n_epochs):
        # if 1D:
        if asa.n_signals == 1:
            if (cum_lengths[idx + 1] - cum_lengths[idx]) < 2:
                # only single sample
                out._data[[0], cum_lengths[idx] : cum_lengths[idx + 1]] = 0
            else:
                out._data[[0], cum_lengths[idx] : cum_lengths[idx + 1]] = np.gradient(
                    asa._data[[0], cum_lengths[idx] : cum_lengths[idx + 1]], axis=1
                )
        elif asa.n_signals == 2:
            if (cum_lengths[idx + 1] - cum_lengths[idx]) < 2:
                # only single sample
                out._data[[0], cum_lengths[idx] : cum_lengths[idx + 1]] = 0
            else:
                out._data[[0], cum_lengths[idx] : cum_lengths[idx + 1]] = (
                    np.linalg.norm(
                        np.gradient(
                            asa._data[:, cum_lengths[idx] : cum_lengths[idx + 1]],
                            axis=1,
                        ),
                        axis=0,
                    )
                )
        else:
            raise TypeError("more than 2D not currently supported!")

    out._data = out._data * fs

    if rectify:
        out._data = np.abs(out._data)

    if smooth:
        out = gaussian_filter(out, fs=fs, sigma=sigma, truncate=truncate)

    return out


def get_threshold_crossing_epochs(asa, t1=None, t2=None, mode="above"):
    """Return epochs where a signal crosses a compound threshold specified by t1
    and t2.

    Parameters
    ----------
    asa : AnalogSignalArray
        AnalogSignalArray containing a single channel
    t1 : float, optional
        Primary threshold. Minimum signal value that has to be reached /
        exceeded during an event. Default is 3 standard deviations above signal
        mean.
    t2 : float, optional
        Secondary threshold. Signal value that defines the event boundaries.
        Default is signal mean.
    mode : string, optional
        Mode of operation. One of ['above', 'below']. If 'above', then return
        epochs where the signal exceeds the compound threshold, and if 'below',
        then return epochs where the signal falls below the compound threshold.
        Default is 'above'.

    Returns
    -------
    epochs : EpochArray
        EpochArray with all the epochs where the signal satisfied the criteria.
    """

    if asa.n_signals > 1:
        raise TypeError("multidimensional AnalogSignalArrays not supported!")
    x = asa.data.squeeze()

    if t1 is None:  # by default, threshold is 3 SDs above mean of x
        t1 = np.mean(x) + 3 * np.std(x)

    if t2 is None:  # by default, revert back to mean of x
        t2 = np.mean(x)

    # compute periods where signal exceeds compound threshold
    epoch_bounds, _, _ = get_events_boundaries(
        x=x, PrimaryThreshold=t1, SecondaryThreshold=t2, mode=mode
    )
    # convert bounds to time in seconds
    epoch_bounds = asa.time[epoch_bounds]
    if len(epoch_bounds) == 0:
        return type(asa._abscissa.support)(empty=True)
    # add 1/fs to stops for open interval
    epoch_bounds[:, 1] += 1 / asa.fs
    # create EpochArray with threshould exceeding bounds
    epochs = type(asa._abscissa.support)(epoch_bounds)
    return epochs


def get_run_epochs(speed, v1=10, v2=8):
    """Return epochs where animal is running at least as fast as
    specified by v1 and v2.

    Parameters
    ----------
    speed : AnalogSignalArray
        AnalogSignalArray containing single channel speed, in units/sec
    v1 : float, optional
        Minimum speed (in same units as speed) that has to be reached /
        exceeded during an event. Default is 10 [units/sec]
    v2 : float, optional
        Speed that defines the event boundaries. Default is 8 [units/sec]

    Returns
    -------
    run_epochs : EpochArray
        EpochArray with all the epochs where speed satisfied the criteria.
    """

    run_epochs = get_threshold_crossing_epochs(asa=speed, t1=v1, t2=v2, mode="above")

    return run_epochs


def get_inactive_epochs(speed, v1=5, v2=7):
    """Return epochs where animal is running no faster than specified by
    v1 and v2.

    Parameters
    ----------
    speed : AnalogSignalArray
        AnalogSignalArray containing single channel speed, in units/sec
    v1 : float, optional
        Minimum speed (in same units as speed) that has to be reached /
        exceeded during an event. Default is 10 [units/sec]
    v2 : float, optional
        Speed that defines the event boundaries. Default is 8 [units/sec]
    Returns
    -------
    inactive_epochs : EpochArray
        EpochArray with all the epochs where speed satisfied the criteria.
    """
    inactive_epochs = get_threshold_crossing_epochs(
        asa=speed, t1=v1, t2=v2, mode="below"
    )
    return inactive_epochs


def spiketrain_union(st1, st2):
    """
    Join two spiketrains together.

    Parameters
    ----------
    st1 : SpikeTrainArray
        First spiketrain.
    st2 : SpikeTrainArray
        Second spiketrain.

    Returns
    -------
    SpikeTrainArray
        Combined spiketrain with joined support.

    Examples
    --------
    >>> combined_st = spiketrain_union(st1, st2)

    Notes
    -----
    WARNING! This function should be improved a lot!
    Currently assumes both spiketrains have the same number of units.
    """
    assert st1.n_units == st2.n_units
    support = st1.support.join(st2.support)

    newdata = []
    for unit in range(st1.n_units):
        newdata.append(np.append(st1.time[unit], st2.time[unit]))

    fs = None
    if st1.fs == st2.fs:
        fs = st1.fs

    return core.SpikeTrainArray(newdata, support=support, fs=fs)


########################################################################
# uncurated below this line!
########################################################################


def find_nearest_idx(array, val):
    """
    Find the index of the nearest value in an array.

    Parameters
    ----------
    array : np.ndarray
        Input array to search in.
    val : float
        Value to find the nearest index for.

    Returns
    -------
    int
        Index into array that is closest to val.

    Examples
    --------
    >>> array = np.array([1, 3, 5, 7, 9])
    >>> find_nearest_idx(array, 4)
    1
    >>> find_nearest_idx(array, 6)
    2

    Notes
    -----
    TODO: A more efficient version using searchsorted should be incorporated:
    Based on answer here: http://stackoverflow.com/questions/2566412/find-nearest-value-in-numpy-array
    """
    return (np.abs(array - val)).argmin()


def find_nearest_indices(array, vals):
    """
    Find indices of nearest values in an array for multiple values.

    Parameters
    ----------
    array : np.ndarray
        Input array to search in.
    vals : np.ndarray
        Array of values to find nearest indices for.

    Returns
    -------
    np.ndarray
        Array of indices into array that are closest to vals.

    Examples
    --------
    >>> array = np.array([1, 3, 5, 7, 9])
    >>> vals = np.array([2, 4, 6, 8])
    >>> find_nearest_indices(array, vals)
    array([0, 1, 2, 3])

    Notes
    -----
    Wrapper around find_nearest_idx().
    """
    return np.array([find_nearest_idx(array, val) for val in vals], dtype=int)


def get_sort_idx(tuning_curves):
    """
    Find indices to sort neurons by maximum firing rate location in tuning curve.

    Parameters
    ----------
    tuning_curves : list of lists
        List where each inner list contains the tuning curve for an individual
        neuron.

    Returns
    -------
    sorted_idx : list
        List of integers that correspond to neurons sorted by the location
        of their maximum firing rate in the tuning curve.

    Examples
    --------
    >>> tuning_curves = [[1, 5, 2], [3, 1, 4], [2, 3, 6]]
    >>> get_sort_idx(tuning_curves)
    [1, 0, 2]  # sorted by position of max firing rate
    """
    tc_max_loc = []
    for i, neuron_tc in enumerate(tuning_curves):
        tc_max_loc.append((i, np.where(neuron_tc == np.max(neuron_tc))[0][0]))
    sorted_by_tc = sorted(tc_max_loc, key=lambda x: x[1])

    sorted_idx = []
    for idx in sorted_by_tc:
        sorted_idx.append(idx[0])

    return sorted_idx


def collapse_time(obj, gap=0):
    """Rebase an object's epochs onto a timeline starting at zero.

    Parameters
    ----------
    obj : EpochArray or time-domain data array
        A regularly sampled signal, an event or value-event array, or a
        binned event or value-event array. Subclasses are supported.
    gap : float, optional
        Nonnegative spacing to leave between consecutive epochs. With the
        default of zero, the epochs form one contiguous interval.

    Returns
    -------
    object
        A new object of the same type. Samples and events retain their
        offsets within each epoch. Binned objects are joined at their bin
        edges and keep their original counts or aggregates. Their source
        events are restricted to the time covered by the bins. Empty
        objects with no time axis are copied.

    Examples
    --------
    Collapse two one-second epochs into a two-second spike train.

    >>> from nelpy import EpochArray, SpikeTrainArray
    >>> from nelpy.utils import collapse_time
    >>> spikes = SpikeTrainArray(
    ...     [2.25, 2.75, 7.75], support=EpochArray([[2, 3], [7, 8]]), fs=100
    ... )
    >>> collapsed = collapse_time(spikes)
    >>> collapsed.support.data.tolist()
    [[0.0, 2.0]]
    >>> collapsed.data[0].tolist()
    [0.25, 0.75, 1.75]

    Leave a quarter-second gap between the epochs.

    >>> spaced = collapse_time(spikes, gap=0.25)
    >>> spaced.support.data.tolist()
    [[0.0, 1.0], [1.25, 2.25]]
    >>> spaced.data[0].tolist()
    [0.25, 0.75, 2.0]

    Rebase the bin centers of a binned spike train. The spike counts
    stay in the same order.

    >>> binned = spikes.bin(ds=0.5)
    >>> binned.bin_centers.tolist()
    [2.25, 2.75, 7.25, 7.75]
    >>> collapsed_binned = collapse_time(binned)
    >>> collapsed_binned.bin_centers.tolist()
    [0.25, 0.75, 1.25, 1.75]
    """
    if not np.isfinite(gap) or gap < 0:
        raise ValueError("gap must be finite and nonnegative")

    binned = isinstance(obj, (core.BinnedEventArray, core.BinnedValueEventArray))
    signal = isinstance(obj, core.RegularlySampledAnalogSignalArray)
    events = isinstance(
        obj, (core.EventArray, core.ValueEventArray, core.StatefulValueEventArray)
    )
    epochs = isinstance(obj, core.EpochArray)
    if not (binned or signal or events or epochs):
        raise TypeError("unsupported type for collapse_time")

    out = obj.copy()
    if binned:
        if obj.n_bins:
            _collapse_time_bins(out, gap)
        return out

    support = obj if epochs else obj.support
    if support.isempty:
        return out

    starts, stops = _collapsed_time_bounds(support.data, gap)
    if epochs:
        return _collapsed_time_support(out, starts, stops, gap)

    new_support = _collapsed_time_support(out.support, starts, stops, gap)
    if signal:
        times = obj.abscissa_vals
        first = np.searchsorted(times, support.starts)
        # Analog restriction retains right-edge samples. Assign a sample on
        # a shared boundary to the epoch that starts there.
        last = np.searchsorted(times, support.stops + 1e-10)
        last[:-1] = np.minimum(last[:-1], first[1:])
        slices = [slice(left, right) for left, right in zip(first, last)]
        out.abscissa_vals = np.concatenate(
            [
                np.minimum(times[section] - old_start + new_start, new_stop)
                for section, old_start, new_start, new_stop in zip(
                    slices, support.starts, starts, stops
                )
            ]
        )
        out._abscissa.support = new_support
        # The data setter refreshes the slicers and clears cached interpolation.
        out.data = np.concatenate([obj.data[:, section] for section in slices], axis=1)
    else:
        _collapse_time_event_data(out, support.data, starts, stops, new_support)

    return out


def _collapsed_time_bounds(intervals, gap):
    if not np.all(np.isfinite(intervals)):
        raise ValueError("collapse_time requires finite support")
    durations = intervals[:, 1] - intervals[:, 0]
    starts = np.r_[0.0, np.cumsum(durations[:-1] + gap)]
    return starts, starts + durations


def _collapsed_time_support(support, starts, stops, gap):
    # Support belongs to the copied object. Its domain was in the old coordinates.
    if gap == 0:
        support._data = np.array([[starts[0], stops[-1]]])
    else:
        support._data = np.column_stack((starts, stops))
    support._domain = None
    return support


def _collapse_time_point_events(times, intervals, starts):
    first, last = np.searchsorted(times, intervals).T
    counts = last - first
    if (
        first[0] == 0
        and last[-1] == times.size
        and np.array_equal(first[1:], last[:-1])
    ):
        shifted = times.copy()
    else:
        # Gather only the covered spikes when the input has unused timestamps.
        output_starts = np.cumsum(counts) - counts
        indices = np.arange(counts.sum(), dtype=first.dtype)
        indices += np.repeat(first - output_starts, counts)
        shifted = times[indices]

    # Subtract the original start first to retain precision at large timestamps.
    shifted -= np.repeat(intervals[:, 0], counts)
    shifted += np.repeat(starts, counts)
    return shifted


def _collapse_time_event_data(out, intervals, starts, stops, support):
    stateful = isinstance(out, core.StatefulValueEventArray)
    series_data = []
    if out.data is not None:
        for series in out.data:
            if series.ndim == 1:
                times = np.asarray(series, dtype=float)
                series_data.append(
                    _collapse_time_point_events(times, intervals, starts)
                )
                continue

            times = np.asarray(series[:, 0], dtype=float)
            indices = np.searchsorted(times, intervals)
            dtype = (
                np.result_type(series.dtype, float)
                if np.issubdtype(series.dtype, np.number)
                else object
            )
            pieces = []
            if stateful:
                end_indices = np.searchsorted(times, intervals[:, 1], side="right")
            for index, ((first, last), (old_start, _), start) in enumerate(
                zip(indices, intervals, starts)
            ):
                rows = series[first:last].astype(dtype)
                rows[:, 0] = times[first:last] - old_start + start
                if stateful:
                    # At each join the next epoch's entry state follows the exit state.
                    rows = rows[(times[first:last] != old_start) | (rows[:, 1] != 2)]
                    exits = series[last : end_indices[index]]
                    exits = exits[exits[:, 1] == 2].astype(rows.dtype)
                    exits[:, 0] = stops[index]
                    rows = np.concatenate((rows, exits))
                pieces.append(rows)
            series_data.append(np.concatenate(pieces))

        if isinstance(out, core.EventArray) and len(series_data) == 1:
            out._data = np.atleast_2d(series_data[0])
        else:
            out._data = ragged_array(series_data)

    out._abscissa.support = support


def _collapse_time_bins(out, gap):
    counts = isinstance(out, core.BinnedEventArray)
    if counts:
        lengths = out.lengths
        edges = np.split(out.bins, np.cumsum(lengths + 1)[:-1])
        source = out.eventarray
    else:
        # Value-event bins store left edges and the final right edge. Use the
        # centers to recover runs, including after slicing away interior bins.
        centers = out.bin_centers
        intervals = out.support.data
        cuts = np.searchsorted(centers, intervals[:, 0])
        breaks = np.flatnonzero(np.diff(centers) > 1.5 * out.ds) + 1
        cuts = np.union1d(cuts, breaks)
        cuts = cuts[(cuts > 0) & (cuts < len(centers))]
        groups = np.split(centers, cuts)
        edges = []
        for group in groups:
            first = group[0]
            origin = intervals[
                np.searchsorted(intervals[:, 0], first, side="right") - 1, 0
            ]
            bin_index = np.rint((first - origin) / out.ds - 0.5)
            edges.append(origin + (bin_index + np.arange(len(group) + 1)) * out.ds)
        source = out.vea

    intervals = np.array([(edge[0], edge[-1]) for edge in edges])
    starts, stops = _collapsed_time_bounds(intervals, gap)
    shifted_edges = [edge - edge[0] + start for edge, start in zip(edges, starts)]
    out._bin_centers = np.concatenate(
        [edge[:-1] + np.diff(edge) / 2 for edge in shifted_edges]
    )
    if gap == 0 or not counts:
        out._bins = np.concatenate(
            [edge[:-1] for edge in shifted_edges] + [shifted_edges[-1][-1:]]
        )
    else:
        out._bins = np.concatenate(shifted_edges)
    if counts:
        if gap == 0:
            out._binned_support = np.array([[0, out.n_bins - 1]])
        out._event_centers = None

    new_support = _collapsed_time_support(out.support, starts, stops, gap)
    out._abscissa.support = new_support
    if source is not None:
        source_support = (
            _collapsed_time_support(source.support, starts, stops, gap)
            if counts
            else new_support
        )
        _collapse_time_event_data(source, intervals, starts, stops, source_support)


def cartesian(xcenters, ycenters):
    """
    Find every combination of elements in two arrays (Cartesian product).

    Parameters
    ----------
    xcenters : np.ndarray
        First array of values.
    ycenters : np.ndarray
        Second array of values.

    Returns
    -------
    cartesian : np.ndarray
        Array of shape (n_samples, 2) containing all combinations.

    Examples
    --------
    >>> x = np.array([1, 2])
    >>> y = np.array([3, 4, 5])
    >>> cartesian(x, y)
    array([[1, 3],
           [1, 4],
           [1, 5],
           [2, 3],
           [2, 4],
           [2, 5]])
    """
    return np.transpose(
        [np.tile(xcenters, len(ycenters)), np.repeat(ycenters, len(xcenters))]
    )
