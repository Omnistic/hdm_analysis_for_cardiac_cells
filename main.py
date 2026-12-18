"""High-density mapping (HDM) of contracting cardiomyocytes from a brightfield TIF stack.

Follows Hansen et al. 2017 (Tissue Eng Part C 23:445):
  1. Split the region of interest into 16x16 px windows that overlap by half (8 px).
  2. For each window, find its displacement relative to a reference frame by phase
     correlation: Hamming window -> FFT -> cross power spectrum -> inverse FFT -> peak,
     refined to subpixel accuracy (Foroosh et al. 2002).
  3. From the displacement field, compute the Green-Lagrange strain tensor, with the start
     of contraction as reference, and keep its minimum principal strain E2 (contraction < 0).
  4. Keep regions contracting more than 0.5%; report the spatial average strain at peak
     contraction ("contractile strain"), the maximum, and the beat frequency, averaged
     over beats.

Additions to make it work on noisy recordings (not in the paper):
  - Beats are found from the image itself; every frame is compared directly with the relaxed
    frame before its own beat (an average of a few quiet frames), so errors do not add up.
  - The phase correlation is repeated a few times, shifting the window by the estimate so far,
    because the Hamming window biases a single estimate toward zero.
  - Displacements that disagree strongly with their neighbours are replaced by their median.
  - Each beat's strain is measured from its own rest level (noise biases E2 slightly negative).
  - A region counts as contracting only if it contracts consistently over beats.
"""

from concurrent.futures import ThreadPoolExecutor
from tkinter import Tk, filedialog

import matplotlib.pyplot as plt
import numpy as np
import tifffile
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import fft2, ifft2
from scipy.ndimage import uniform_filter1d

# --- Settings ---------------------------------------------------------------------------------
FPS = 87.7  # frames per second
WINDOW = 16  # window size (px)
STEP = WINDOW // 2  # window spacing (px): half a window, as in the paper
N_AVG = 5  # strain is computed across this many windows
THRESHOLD = 0.005  # a region must contract more than 0.5% ...
SEM_FACTOR = 3  # ... and by more than 3 standard errors across beats
REF_FRAMES = 5  # quiet frames averaged into each beat's reference image
N_ITER = 6  # phase-correlation passes per window

HAMMING = np.outer(np.hamming(WINDOW), np.hamming(WINDOW)).astype(np.float32)
PAD = WINDOW // 2  # margin around each window, so it can be shifted back
K = (2j * np.pi * np.fft.fftfreq(WINDOW + 2 * PAD)).astype(np.complex64)


# --- 1. Beats -----------------------------------------------------------------------------------
def find_beats(stack):
    """Beat frequency (Hz) and the frame just before each contraction starts.

    The image changes most while cells move, so the mean intensity change over 3 frames shows
    two spikes per beat: contraction, then relaxation. A contraction is the first spike
    after a long quiet period.
    """
    motion = uniform_filter1d(np.abs(stack[3:] - stack[:-3]).mean(axis=(1, 2)), 5)

    # rough beat period: the lag at which the motion signal best repeats itself
    x = motion - motion.mean()
    autocorr = np.correlate(x, x, mode="full")[len(x) - 1 :]
    lags = np.arange(int(FPS / 5), int(FPS / 0.3))  # 0.3 to 5 Hz
    period = lags[autocorr[lags].argmax()]

    base = np.median(motion)
    moving = motion > base + 0.4 * (np.percentile(motion, 99) - base)
    onsets = np.flatnonzero(moving[1:] & ~moving[:-1]) + 1
    quiet = int(0.35 * period)
    contractions = [o for o in onsets if o > REF_FRAMES + 1 and not moving[max(0, o - quiet) : o].any()]
    starts = np.array(contractions) - 2  # step back into the quiet period

    beat_hz = FPS * (len(starts) - 1) / (starts[-1] - starts[0])
    return beat_hz, starts


# --- 2. Displacements (HDM) ---------------------------------------------------------------------
def windows(image, size):
    """Overlapping size x size windows every STEP px: (rows, cols, size, size)."""
    return sliding_window_view(image, (size, size))[::STEP, ::STEP]


def spectrum(w):
    """FFT of each window after removing its mean and applying the Hamming window."""
    return fft2((w - w.mean(axis=(-2, -1), keepdims=True)) * HAMMING, workers=1)


def phase_correlation(F, G):
    """Shift of each window from spectrum F to spectrum G.

    The inverse FFT of the normalised cross power spectrum is a sharp peak at the shift;
    the Foroosh formula refines it with the larger neighbouring value.
    """
    R = F.conj() * G
    c = ifft2(R / (np.abs(R) + 1e-12), workers=1).real
    rows, cols = np.indices(c.shape[:2])
    py, px = np.unravel_index(c.reshape(*c.shape[:2], -1).argmax(-1), (WINDOW, WINDOW))

    def refine(peak, before, after):
        side = np.where(after > before, 1, -1)
        neighbour = np.maximum(after, before)
        return np.clip(side * neighbour / (neighbour + peak), -1, 1)

    peak = c[rows, cols, py, px]
    n = WINDOW
    dy = py + refine(peak, c[rows, cols, (py - 1) % n, px], c[rows, cols, (py + 1) % n, px])
    dx = px + refine(peak, c[rows, cols, py, (px - 1) % n], c[rows, cols, py, (px + 1) % n])
    wrap = lambda d: (d + n / 2) % n - n / 2  # peaks past the middle are negative shifts
    return wrap(dx), wrap(dy)


def remove_outliers(d, threshold=3.0, eps=0.1):
    """Normalised median test (Westerweel & Scarano 2005): a value that differs from the median
    of its 8 neighbours much more than they differ among themselves is replaced by that median."""
    neighbours = np.delete(sliding_window_view(np.pad(d, 1, mode="edge"), (3, 3)).reshape(*d.shape, 9), 4, -1)
    median = np.median(neighbours, axis=-1)
    spread = np.median(np.abs(neighbours - median[..., None]), axis=-1)
    return np.where(np.abs(d - median) / (spread + eps) > threshold, median, d)


def displacement(reference, frame):
    """Displacement (dx, dy) in px of every window of `frame` relative to the reference spectra.

    Repeated phase correlation: shift each window back by the estimate so far (in Fourier
    space, using a margin of PAD px around it), measure what is left, and add it.
    """
    padded = fft2(windows(np.pad(frame, PAD, mode="reflect"), WINDOW + 2 * PAD), workers=1)
    dx = np.zeros(reference.shape[:2], np.float32)
    dy = np.zeros(reference.shape[:2], np.float32)
    for i in range(N_ITER):
        shift_back = np.exp(K * dy[..., None])[..., :, None] * np.exp(K * dx[..., None])[..., None, :]
        shifted = ifft2(padded * shift_back, workers=1).real[..., PAD:-PAD, PAD:-PAD]
        rx, ry = phase_correlation(reference, spectrum(shifted))
        if i > 0:  # later passes only refine; limiting them stops estimates running away
            rx, ry = np.clip(rx, -1, 1), np.clip(ry, -1, 1)
        dx, dy = dx + rx, dy + ry
    return remove_outliers(dx), remove_outliers(dy)


def measure_displacements(stack, starts):
    """Displacements u, v (frames, rows, cols) of every frame from starts[0] to starts[-1],
    each relative to the relaxed reference of its own beat."""
    frames = np.arange(starts[0], starts[-1])
    beat_start = starts[np.searchsorted(starts, frames, side="right") - 1]
    # reference: average of the quiet frames just before the beat (less noise, and no frame
    # is ever compared with itself)
    references = {s: spectrum(windows(stack[s - REF_FRAMES : s].mean(axis=0), WINDOW)) for s in starts}

    u, v = [], []
    with ThreadPoolExecutor(8) as pool:  # frames are independent: measure 8 at a time
        results = pool.map(lambda t, s: displacement(references[s], stack[t]), frames, beat_start)
        for i, (dx, dy) in enumerate(results):
            u.append(dx)
            v.append(dy)
            print(f"\r  frame {i + 1}/{len(frames)}", end="")
    print()
    return np.array(u), np.array(v)


# --- 3. Strain ------------------------------------------------------------------------------------
def principal_strain(u, v):
    """Minimum principal Green-Lagrange strain E2 from displacements u, v (frames, rows, cols).

    Gradients are central differences across N_AVG windows, so the strain grid loses
    N_AVG // 2 windows on each side.
    """
    k = N_AVG // 2
    inner = slice(k, -k)
    dist = 2 * k * STEP  # px between the two windows of each difference
    du_dx, dv_dx = [(a[:, inner, 2 * k :] - a[:, inner, : -2 * k]) / dist for a in (u, v)]
    du_dy, dv_dy = [(a[:, 2 * k :, inner] - a[:, : -2 * k, inner]) / dist for a in (u, v)]

    Exx = du_dx + 0.5 * (du_dx**2 + dv_dx**2)
    Eyy = dv_dy + 0.5 * (du_dy**2 + dv_dy**2)
    Exy = 0.5 * (du_dy + dv_dx + du_dx * du_dy + dv_dx * dv_dy)
    return (Exx + Eyy) / 2 - np.sqrt(((Exx - Eyy) / 2) ** 2 + Exy**2)


# --- 4. Analysis ----------------------------------------------------------------------------------
def analyze(E2, u, v, starts):
    """Contracting regions and strain results. starts: beat starts, counted from E2's first frame."""
    # split into beats; measure each beat from its rest level (median of its last quarter)
    beats = np.split(E2, starts[1:-1])
    beats = [b - np.median(b[-len(b) // 4 :], axis=0) for b in beats]
    E2 = np.concatenate(beats)

    # the average beat (beats cut to the shortest length); noise averages out, contraction not
    n = min(len(b) for b in beats)
    beats = np.array([b[:n] for b in beats])  # (beats, frames, rows, cols)
    average = beats.mean(axis=0)
    error = beats.std(axis=0) / np.sqrt(len(beats))  # standard error across beats

    # each region at its own peak (parts of a monolayer contract at slightly different times)
    peak_frame = average.argmin(axis=0)[None]
    peak = np.take_along_axis(average, peak_frame, axis=0)[0]
    peak_error = np.take_along_axis(error, peak_frame, axis=0)[0]
    contracting = (peak < -THRESHOLD) & (peak < -SEM_FACTOR * peak_error) & (-peak > average.max(axis=0))

    # results per beat, at the frame where the contracting regions are most contracted
    trace = E2[:, contracting].mean(axis=1)
    per_beat = beats[:, :, contracting]  # (beats, frames, regions)
    at_peak = per_beat[np.arange(len(beats)), per_beat.mean(axis=2).argmin(axis=1)]  # (beats, regions)

    # how far each region moves in the average beat, whether it deforms or not
    k = N_AVG // 2
    u_avg, v_avg = [np.mean([b[:n] for b in np.split(a, starts[1:-1])], axis=0)[:, k:-k, k:-k] for a in (u, v)]

    return trace, contracting, {
        "contractile strain": -at_peak.mean(axis=1).mean(),  # spatial average at peak
        "max contractile strain": -at_peak.min(axis=1).mean(),  # largest local value at peak
        "contracting area": contracting.mean(),
        "strain map": peak,
        "motion map": np.hypot(u_avg, v_avg).max(axis=0),
    }


# --- Run ------------------------------------------------------------------------------------------
if __name__ == "__main__":
    Tk().withdraw()
    path = filedialog.askopenfilename(filetypes=[("TIF stack", "*.tif *.tiff")])
    stack = tifffile.imread(path).astype(np.float32)  # (frames, height, width)

    beat_hz, starts = find_beats(stack)
    print(f"{len(starts) - 1} full beats, frames {starts[0]}-{starts[-1] - 1}; measuring displacements...")
    u, v = measure_displacements(stack, starts)
    E2 = principal_strain(u, v)
    trace, contracting, results = analyze(E2, u, v, starts - starts[0])

    print(f"beat frequency:          {beat_hz:.2f} Hz")
    print(f"contractile strain:      {results['contractile strain'] * 100:.2f} %  (mean over beats)")
    print(f"max contractile strain:  {results['max contractile strain'] * 100:.2f} %  (mean over beats)")
    print(f"contracting area:        {results['contracting area'] * 100:.0f} % of grid")

    # maps are drawn over the image, each value centred on its window
    k = N_AVG // 2
    rows, cols = contracting.shape
    left = k * STEP + WINDOW / 2 - STEP / 2
    extent = [left, left + cols * STEP, left + rows * STEP, left]
    image = stack[starts[0]]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19, 5))
    ax1.imshow(image, cmap="gray")
    strain_map = np.ma.masked_where(~contracting, results["strain map"] * 100)
    im = ax1.imshow(strain_map, cmap="jet_r", extent=extent, alpha=0.6, vmax=0)
    fig.colorbar(im, ax=ax1, label="E2 at peak contraction (%), average beat")
    ax1.set_title("contracting regions")

    ax2.imshow(image, cmap="gray")
    im = ax2.imshow(results["motion map"], cmap="magma", extent=extent, alpha=0.6)
    fig.colorbar(im, ax=ax2, label="peak displacement (px), average beat")
    ax2.set_title("motion, all regions")

    time = (starts[0] + np.arange(len(trace))) / FPS
    ax3.plot(time, trace * 100)
    ax3.plot((starts[:-1]) / FPS, np.zeros(len(starts) - 1), "o", label="beat start")
    ax3.set_xlabel("time (s)")
    ax3.set_ylabel("E2 of contracting regions (%)")
    ax3.set_title(f"beat frequency {beat_hz:.2f} Hz")
    ax3.legend()
    plt.tight_layout()
    plt.show()
