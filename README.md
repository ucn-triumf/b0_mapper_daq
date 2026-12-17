# FluxgateBox

Python interface to the TUCAN fluxgate magnetometer readout box (DE10-Nano with 12 AD4112 ADCs, up to 16 Mag690 three-axis fluxgates). It records waveforms from one or more fluxgates at once and saves one file per measurement. It was written for mapping a 3D volume in a sinusoidal B field.

Source: `FluxgateBox.py`. Device firmware and protocol: `Magnetometer Code Development Rev0/docs/ETHERNET_INTERFACE.md`.

Requirements: `pyzmq`, `numpy`. `h5py` is only needed for `.h5` files, `matplotlib` only for `live_draw`.

---

## Contents

1. [Basic example: mapping](#1-basic-example-mapping)
2. [Advanced example](#2-advanced-example)
3. [Reading data files](#3-reading-data-files)
4. [Concepts](#4-concepts)
5. [Filters and sampling](#5-filters-and-sampling)
6. [API reference](#6-api-reference)
7. [File format](#7-file-format)
8. [Caveats](#8-caveats)

---

## 1. Basic example: mapping

This example records two fluxgates at each point of a grid, in a 7 Hz field, and writes one HDF5 file per point.

```python
import time
import numpy as np
from FluxgateBox import FluxgateBox

DRIVE_FREQ_HZ = 7.0
RECORD_S = 2.0

box = FluxgateBox(ip="142.90.151.5")

# configure: setters write registers, toggle_reset applies them
box.set_magnetometers([1, 5])                     # labels on the box, 1-16
rate_hz, gain = box.set_sample_rate(100, drive_freq_hz=DRIVE_FREQ_HZ)
box.toggle_reset()
print(f"{rate_hz:.1f} Hz per magnetometer, filter gain at {DRIVE_FREQ_HZ} Hz: {gain:.4f}")

box.start()                                       # background polling; keep it running

positions_mm = [(x, y, z) for x in range(0, 100, 20)
                          for y in range(0, 100, 20)
                          for z in range(0, 100, 20)]
for point, position in enumerate(positions_mm):
    move_to(position)                             # your stage code
    box.start_record()                            # discards data from the move
    time.sleep(RECORD_S)
    waveforms = box.stop_record()                 # {1: array, 5: array}
    box.save_waveforms(f"point_{point:04d}.h5", waveforms,
                       metadata={"position_mm": position,
                                 "drive_freq_hz": DRIVE_FREQ_HZ,
                                 "filter_gain": gain})

box.stop()
```

`set_sample_rate(100, drive_freq_hz=7.0)` selects rate code 13. Magnetometers 1 and 5 then arrive at 100.2 Hz each, and the filter gain at 7 Hz is 0.998.

---

## 2. Advanced example

This example sets every option explicitly:
- Three fluxgates, one from each of three ADC groups.
- Rate code chosen by hand, to null 60 Hz mains.
- Settle delay.
- Recording time set to a whole number of drive periods.
- A point is repeated if the box dropped data.
- `.npz` output, with the full configuration in the metadata.

```python
import os
import time
import warnings
import numpy as np
from FluxgateBox import FluxgateBox, filter_gain, message_rate

DRIVE_FREQ_HZ = 7.0
NUMBER_OF_PERIODS = 20                            # whole periods: no partial-cycle bias in the fit
SETTLE_S = 0.5                                    # wait after each move for vibration to die down
MAX_ATTEMPTS = 3
MAGNETOMETERS = [1, 5, 9]                         # one per ADC group: no shared ADCs

box = FluxgateBox(ip="142.90.151.5", poll_ms=1)

# --- configure ---------------------------------------------------------------
box.set_magnetometers(MAGNETOMETERS)
box.set_delay(1)                                  # 32 us after each channel switch (crosstalk)
box.set_filter(0)                                 # enhanced 50/60 Hz post-filter off
box.set_rate(15)                                  # sinc5+sinc1, notch 59.98 Hz: nulls 60 Hz + harmonics
box.toggle_reset()

# check the configuration read back from the box
rate_code, delay_code, bitmask = box.rate, box.delay, box.bitmask
assert box.magnetometers == MAGNETOMETERS, f"enabled {box.magnetometers}, wanted {MAGNETOMETERS}"
assert not box.sinc3, "sinc3 is selected; filter_gain and message_rate assume sinc5+sinc1"
rate_hz = message_rate(rate_code, bitmask, delay_code)
gain = filter_gain(rate_code, DRIVE_FREQ_HZ)
assert rate_hz > 2 * DRIVE_FREQ_HZ, f"{rate_hz:.1f} Hz is too slow for a {DRIVE_FREQ_HZ} Hz field"
print(f"code {rate_code}: {rate_hz:.2f} Hz per magnetometer, gain {gain:.4f}")

configuration = {"drive_freq_hz": DRIVE_FREQ_HZ,
                 "filter_gain": gain,
                 "expected_rate_hz": rate_hz,
                 "magnetometers": MAGNETOMETERS}

box.start()
time.sleep(0.5)                                   # first messages after toggle_reset can mix old/new

# --- map ---------------------------------------------------------------------
x_mm, y_mm, z_mm = np.meshgrid(np.linspace(-50, 50, 5),
                               np.linspace(-50, 50, 5),
                               np.linspace(0, 200, 9), indexing="ij")
positions_mm = np.column_stack((x_mm.ravel(), y_mm.ravel(), z_mm.ravel()))
os.makedirs("map", exist_ok=True)

for point, position in enumerate(positions_mm):
    move_to(position)                             # your stage code
    time.sleep(SETTLE_S)

    for attempt in range(MAX_ATTEMPTS):
        box.start_record()
        time.sleep(NUMBER_OF_PERIODS / DRIVE_FREQ_HZ)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            waveforms = box.stop_record()
        if not caught:
            break
        print(f"point {point}: {caught[0].message}, retrying")
    else:
        raise RuntimeError(f"point {point}: data dropped in {MAX_ATTEMPTS} attempts")

    box.save_waveforms(f"map/point_{point:04d}.npz", waveforms,
                       metadata={**configuration,
                                 "point": point,
                                 "position_mm": position,
                                 "attempts": attempt + 1})

box.stop()
```

With `[1, 5, 9]` at rate code 15 and delay code 1, each magnetometer arrives at about 29.7 Hz. The gain at 7 Hz is 0.978. Code 15 nulls 60 Hz mains and all its harmonics, so they cannot alias into the 7 Hz signal.

---

## 3. Reading data files

`load_waveforms` reads either format and returns the same dict layout that `stop_record()` gives, plus the settings and metadata.

### 3.1 One file

```python
from FluxgateBox import load_waveforms

MAG690_SCALE_V_PER_UT = 0.1                       # +/-100 uT model

waveforms, settings, metadata = load_waveforms("point_0000.h5")   # .npz works the same way
print(settings)    # {'rate': 13, 'sinc3': False, 'enhanced_filter': 0, 'delay': 0, 'bitmask': 17}
print(metadata)    # {'position_mm': array([0, 0, 0]), 'drive_freq_hz': 7.0, 'filter_gain': 0.998...}
print(sorted(waveforms))                          # magnetometers in the file, e.g. [1, 5]

wave = waveforms[1]                               # magnetometer 1, shape (n_samples, 5)
tx_counter = wave[:, 0]                           # message counter (gaps = dropped messages)
time_s = wave[:, 1]                               # box time, s since boot
volts = wave[:, 2:5]                              # Vx, Vy, Vz at the ADC input
field_ut = volts / MAG690_SCALE_V_PER_UT          # Bx, By, Bz in uT
print(f"{len(wave)} samples over {time_s[-1] - time_s[0]:.2f} s, "
      f"mean field {field_ut.mean(axis=0)} uT")
```

Columns are named in `WAVEFORM_COLUMNS = ("tx_counter", "time", "Vx", "Vy", "Vz")`.

### 3.2 A whole map

```python
import glob
import numpy as np
from FluxgateBox import load_waveforms

MAG690_SCALE_V_PER_UT = 0.1
MAGNETOMETER = 1

positions_mm = []                                 # one (x, y, z) per point
fields_ut = []                                    # one (n_samples, 3) array per point
for filename in sorted(glob.glob("map/point_*.npz")):
    waveforms, settings, metadata = load_waveforms(filename)
    positions_mm.append(metadata["position_mm"])
    fields_ut.append(waveforms[MAGNETOMETER][:, 2:5] / MAG690_SCALE_V_PER_UT)
positions_mm = np.array(positions_mm)             # shape (n_points, 3)

# sample counts differ slightly between points, so keep a list or reduce per point
mean_ut = np.array([field.mean(axis=0) for field in fields_ut])   # (n_points, 3)
rms_ut = np.array([field.std(axis=0) for field in fields_ut])     # AC rms per axis
```

### 3.3 Without `FluxgateBox.py`

The files are plain `.npz` / HDF5, so they can be read directly, for example on a machine without `pyzmq`. Names are listed in section 7.

```python
import numpy as np
import h5py

with np.load("map/point_0000.npz") as npz_file:
    wave = npz_file["mag_1"]                      # (n_samples, 5)
    position_mm = npz_file["meta_position_mm"]
    rate_code = int(npz_file["setting_rate"])

with h5py.File("point_0000.h5", "r") as h5file:
    wave = h5file["mag_1"][()]                    # whole dataset
    first_samples = h5file["mag_1"][:1000]        # partial read: only these rows from disk
    position_mm = h5file.attrs["meta_position_mm"]
    rate_code = int(h5file.attrs["setting_rate"])
```

---

## 4. Concepts

### 4.1 Magnetometer numbering

All of the user-facing API numbers magnetometers 1–16, the same as the labels on the box:
- `set_magnetometers`, `magnetometers`
- `get_volts`, `get_time`
- the waveform dict keys and the `mag_<n>` names in files.

The device itself sends a 0-based `mag_id`. `poll()` adds 1 to it when the message arrives.

### 4.2 Configuration is latched by `toggle_reset`

The setters (`set_magnetometers`, `set_bitmask`, `set_rate`, `set_sample_rate`, `set_filter`, `set_delay`) only write control registers on the box. The ADCs keep their old settings until `toggle_reset()` pulses the ADC soft reset. All 12 ADCs share the rate, filter and delay settings; only the channel enables differ between them.

The readback properties (`rate`, `delay`, `bitmask`, …) return the register contents. Before `toggle_reset()` these can differ from what the ADCs are actually running.

### 4.3 Data flow

1. Each ADC cycles through its enabled channels. Every conversion is pushed into an FPGA FIFO.
2. The `mzmq` daemon on the box keeps the latest value per axis. Once all three axes of a magnetometer have a new value, it publishes one 32-byte message on port 5555: `tx_counter, sec, nsec, status, mag_id, x, y, z`.
3. `poll()` (in the background thread started by `start()`) drains these messages. It keeps the latest one per magnetometer in `data`. While recording, it also appends every message to the record buffer.
4. `stop_record()` converts the buffer to one `(n, 5)` array per magnetometer, with columns `tx_counter, time, Vx, Vy, Vz`.

### 4.4 Timestamps

`time` is the box's `CLOCK_MONOTONIC_RAW` (seconds since the box booted) at the moment the message was **sent**, not when the samples were taken. It includes FIFO and polling jitter of the order of the sample period.
- **Sample period:** each ADC runs on its own internal oscillator, so the true period differs slightly from the nominal one. Get it from a straight-line fit of `time` against sample index, e.g. `index = np.arange(len(wave)); time_s = np.polyval(np.polyfit(index, wave[:, 1], 1), index)`. Individual timestamp differences are too noisy.
- **Axes are not simultaneous:** the three axes of one message are converted one after another, and two of them are usually on a different ADC from the third. The skew can be up to one sample period.
- **Fluxgates are not synchronised:** different magnetometers on different ADCs run on independent clocks. Amplitudes are unaffected, but relative phases between axes or fluxgates are only good to about one sample period.

### 4.5 Dropped messages

`tx_counter` increments once per message across all magnetometers. The box queues at most 256 messages; when the host does not keep up, further messages are dropped silently. `stop_record()` checks `tx_counter` for gaps and issues a `UserWarning` with the number lost. With `start()` running and the default `poll_ms=1`, a Python host has kept up with 25 000 messages/s in tests on a local fake stream.

### 4.6 Units

Waveforms are in volts at the ADC input. To convert to field, use `B [µT] = V / S`, where S is the Mag690 scale:

| Mag690 range | S |
|---|---|
| ±100 µT | 0.1 V/µT |
| ±300 µT | 0.033 V/µT |
| ±500 µT | 0.02 V/µT |
| ±1000 µT | 0.01 V/µT |

One ADC step (LSB) is 2.98 µV, which is 0.03 nT at 0.1 V/µT.

---

## 5. Filters and sampling

### 5.1 Signal chain

```
Mag690 axis (±10 V, DC–1.5 kHz) → AD4112 ÷10 divider + buffer → 4-channel mux
  → Σ-Δ modulator (1 MHz) → sinc5 (÷32 → 31.25 kSPS) → sinc1 (average D samples) → [50/60 Hz post-filter]
                          or sinc3 (variable decimation)
```

### 5.2 Multiplexing sets the rate

Each AD4112 measures up to 4 axes through one modulator and filter. After every channel switch, the filter has to settle completely before it outputs a valid value. For an ADC with N enabled channels, settling time `t_settle` and settle delay `t_delay`, each axis updates at:

```
f_axis = 1 / (N × (t_settle + t_delay))    N ≥ 2
f_axis = single-channel output data rate   N = 1
```

A magnetometer's message rate is the slowest `f_axis` of its three axes. `message_rate()` calculates this for any mask.

Channel map (which axes share an ADC):

| ADC | CH0 | CH1 | CH2 | CH3 | | ADC | CH0 | CH1 | CH2 | CH3 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | Z2 | Y2 | Z1 | Y1 | | 6 | Z6 | Y6 | Z5 | Y5 |
| 1 | Z3 | Y3 | X2 | X1 | | 7 | Z7 | Y7 | X6 | X5 |
| 2 | X4 | X3 | Z4 | Y4 | | 8 | X8 | X7 | Z8 | Y8 |
| 3 | Z10 | Y10 | Z9 | Y9 | | 9 | Z14 | Y14 | Z13 | Y13 |
| 4 | Z11 | Y11 | X10 | X9 | | 10 | Z15 | Y15 | X14 | X13 |
| 5 | X12 | X11 | Z12 | Y12 | | 11 | X16 | X15 | Z16 | Y16 |

Magnetometers 1–4 share ADCs 0–2, 5–8 share ADCs 6–8, 9–12 share ADCs 3–5, and 13–16 share ADCs 9–11. To record several fluxgates at the highest rate, take one from each group and avoid 4, 8, 12 and 16, which have all three axes on one ADC.

Maximum message rate (rate code 0, no delay):

| Enabled | Rate per magnetometer |
|---|---|
| `[1]`, `[1, 5]`, `[1, 5, 9, 13]` | 3106 Hz |
| `[4]` | 2070 Hz |
| `[1, 2]` | 1553 Hz |
| all 16 | 1553 Hz (about 25 000 messages/s in total) |

The Mag690 bandwidth is about 1.5 kHz, so going faster than about 3 kHz gains nothing.

### 5.3 sinc5+sinc1 (default, `set_rate(code)`)

The sinc5 stage decimates the modulator output to 31.25 kSPS. The sinc1 stage is a boxcar that averages D of those samples. It has a null at every multiple of its notch frequency `31250 / D`. At codes ≥ 9 the filter settles in one conversion, so it is the best choice when several channels share an ADC. Codes 0–8 run faster than the filter can settle: noise rises steeply and the rate is limited by `t_settle`.

The noise figures are µV rms at the ADC input. Multiply by 0.01 to get nT rms for the ±100 µT Mag690.

| Code | ODR (SPS) | t_settle | Notch (Hz) | Per axis, 4 ch | Noise (µV) | sinc3 t_settle | sinc3 per axis, 4 ch | sinc3 noise (µV) |
|---|---|---|---|---|---|---|---|---|
| 0–5 | 31250 | 161 µs | 31250 | 1553 Hz | 106 | 97 µs | 2577 Hz | 1035 |
| 6 | 15625 | 193 µs | 15625 | 1295 Hz | 94 | 193 µs | 1295 Hz | 158 |
| 7 | 10417 | 225 µs | 10417 | 1111 Hz | 82 | 289 µs | 865 Hz | 77 |
| 8 | 5208 | 321 µs | 5208 | 779 Hz | 62 | 577 µs | 433 Hz | 50 |
| 9 | 2597 | 385 µs | 3906 | 649 Hz | 47 | 1.15 ms | 217 Hz | 34 |
| 10 | 1007 | 993 µs | 1157 | 252 Hz | 27 | 2.98 ms | 84 Hz | 22 |
| 11 | 504 | 1.99 ms | 539 | 126 Hz | 21 | 5.95 ms | 42 Hz | 15 |
| 12 | 381 | 2.63 ms | 401 | 95 Hz | 17 | 7.49 ms | 33 Hz | 13 |
| 13 | 200.3 | 4.99 ms | 206 | 50 Hz | 13 | 14.98 ms | 16.7 Hz | 10 |
| 14 | 100.2 | 9.99 ms | 102 | 25 Hz | 8 | 29.95 ms | 8.3 Hz | 7.3 |
| 15 | 59.52 | 16.8 ms | **59.98** | 14.9 Hz | 7 | 50.02 ms | 5.0 Hz | 6.2 |
| 16 | 49.68 | 20.13 ms | **50** | 12.4 Hz | 7 | 60 ms | 4.2 Hz | 5.3 |
| 17 | 20.01 | 49.98 ms | 20.06 | 5.0 Hz | 4 | 149.95 ms | 1.7 Hz | 4.9 |
| 18 | 16.63 | 60.13 ms | 16.67 | 4.2 Hz | 4 | 180 ms | 1.4 Hz | 4.2 |
| 19 | 10 | 100 ms | 10 | 2.5 Hz | 3.7 | 300 ms | 0.83 Hz | 3.7 |
| 20 | 5 | 200 ms | 5 | 1.25 Hz | 3.4 | 600 ms | 0.42 Hz | 3.5 |
| 21 | 2.5 | 400 ms | 2.5 | 0.63 Hz | 2.4 | 1.2 s | 0.21 Hz | 3.0 |
| 22 | 1.25 | 800 ms | 1.25 | 0.31 Hz | 2.3 | 2.4 s | 0.10 Hz | 2.9 |

The "Per axis, 4 ch" columns assume all four channels of each ADC are enabled (all 16 magnetometers) and no settle delay. With fewer channels per ADC the rate is higher; use `message_rate()`. Codes 23–31 are reserved.

Mains rejection:
- Code 15 nulls 60 Hz and all its harmonics. TRIUMF mains is 60 Hz.
- Code 16 does the same for 50 Hz.
- Codes 19–22 null both 50 and 60 Hz.

### 5.4 sinc3 (`set_rate(code | 0x80000000)`)

A third-order sinc filter. Its notches are deeper and wider, so they tolerate drift in the interference frequency better. It needs 3 conversions to settle, so when channels are multiplexed the rate is about 1/3 of sinc5+sinc1 at the same code. It is best when each ADC has a single channel enabled. It cannot be combined with the enhanced filter. `message_rate`, `filter_gain` and `set_sample_rate` do not model sinc3.

### 5.5 Enhanced 50/60 Hz post-filter (`set_filter(val)`)

A post-filter after sinc5+sinc1 that rejects 50 Hz ± 1 Hz and 60 Hz ± 1 Hz at the same time, at the cost of a long settling time. The post-filter sets the output rate. Only valid with sinc5+sinc1. It is not modelled by `message_rate` or `filter_gain`, and `set_sample_rate` turns it off.

| `val` | Output rate | t_settle | 50/60 Hz rejection | Noise (µV) | Per axis, 4 ch |
|---|---|---|---|---|---|
| 0 | off | | | | |
| 2 | 27.27 SPS | 36.67 ms | 47 dB | 6.44 | 6.8 Hz |
| 3 | 25 SPS | 40.0 ms | 62 dB | 6.09 | 6.25 Hz |
| 5 | 20 SPS | 50.0 ms | 85 dB | 5.54 | 5.0 Hz |
| 6 | 16.667 SPS | 60.0 ms | 90 dB | 5.38 | 4.2 Hz |

Values 1, 4 and 7 are invalid.

### 5.6 Settle delay (`set_delay(code)`)

Dead time after each channel switch, to let the analogue front end settle on the new input:

| Code | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| Delay | 0 | 32 µs | 128 µs | 320 µs | 800 µs | 1.6 ms | 4 ms | 8 ms |

The delay adds to `t_settle` in the rate formula but does no averaging, so it lowers the rate without lowering the noise. It has no effect on an ADC with only one channel enabled. Leave it at 0 unless a step on one axis leaks into the next channel on the same ADC.

### 5.7 Aliasing

Each axis averages over about `t_settle`, but it is sampled only every `N × (t_settle + t_delay)`. For N ≥ 2 the sample period is at least twice as long as the averaging window, so there is effectively **no anti-alias filtering**. Anything above half the message rate folds into the band, unless it falls on a filter notch. A component at frequency `f_i` appears at `|f_i − m × f_rate|` for the integer m that brings it below `f_rate / 2`.

### 5.8 Measuring a sinusoid

- **Nyquist:** the message rate must exceed twice the drive frequency. `set_sample_rate(..., drive_freq_hz=f)` enforces this.
- **Filter gain:** each sample averages the field over its conversion window, which attenuates a sinusoid by `filter_gain(rate_code, f)`. This is 1 well below the notch and 0 exactly on a notch or its multiples. Divide fitted amplitudes by it. Once the Nyquist condition holds, the gain is ≥ about 0.90.
- **Interference:** make sure mains harmonics do not alias onto the drive frequency. The safest way is to null them with code 15 (60 Hz) or 16 (50 Hz), provided the resulting rate is still above twice the drive frequency.
- **Record length:** record a whole number of drive periods, so the fit has no partial-cycle bias.

---

## 6. API reference

### 6.1 `FluxgateBox(ip="142.90.151.5", poll_ms=1)`

Opens a ZeroMQ SUB socket on `tcp://<ip>:5555` (data) and a REQ socket on `tcp://<ip>:5556` (registers). It does not contact the box until a register is read or written.

| Argument | Type | Meaning |
|---|---|---|
| `ip` | str | IP address of the box |
| `poll_ms` | float | Wait between polls of the background thread, in ms |

| Attribute | Type | Meaning |
|---|---|---|
| `data` | dict | Latest message per magnetometer. Key: magnetometer 1–16. Value: `[tx_counter, time (s since box boot), status, Vx, Vy, Vz (V)]` |
| `interval` | float | `poll_ms` in seconds |
| `socket_sub`, `socket_req` | zmq.Socket | Data and command sockets |

### 6.2 Polling

**`start()`** starts the background thread that calls `poll()` every `poll_ms`. It raises `AssertionError` if the thread is already running, or if `stop()` has already closed the data socket.

**`stop()`** stops the thread and waits for it to end. This also closes the data socket, so to poll again, create a new `FluxgateBox`.

**`poll()`** receives all queued messages without blocking. It updates `data` and, while recording, appends every message to the record buffer. While `live_draw` runs, it also appends the drawn magnetometers' messages to its rolling buffers. Call it yourself only if `start()` is not used; then call it often enough that the box's 256-message queue does not overflow.

### 6.3 Recording

**`start_record()`** discards everything received so far and starts an empty record buffer. Calling it while recording restarts the recording. Messages still in transit from just before the call (≲ `poll_ms` with `start()` running) can still end up in the record.

**`stop_record()` → dict** stops recording and returns the waveforms.
- **Returns:** `{magnetometer: np.ndarray (n, 5)}` with columns `WAVEFORM_COLUMNS = ("tx_counter", "time", "Vx", "Vy", "Vz")`. `time` is in seconds since the box booted; voltages are in V.
- **Warns:** `UserWarning` if no messages were recorded, or if `tx_counter` has gaps (messages dropped).
- **Raises:** `AssertionError` if `start_record()` was not called. `RuntimeError` if the polling thread from `start()` has died (its traceback is printed when it dies).

**`save_waveforms(filename, waveforms, metadata=None)`** writes the waveforms, the box settings and the metadata to one file. See section 7 for the layout.

| Argument | Type | Meaning |
|---|---|---|
| `filename` | str | Path ending in `.npz`, `.h5` or `.hdf5`. The extension selects the format |
| `waveforms` | dict | Output of `stop_record()` |
| `metadata` | dict | Optional, per-measurement values, e.g. `{"position_mm": (x, y, z)}`. Keys are str. Values are numbers, bools, strings or numeric sequences |

- **Settings:** it reads `rate`, `sinc3`, `enhanced_filter`, `delay` and `bitmask` from the box when called, so the box must answer on port 5556.
- **Raises:** `AssertionError` for an unsupported extension or a metadata value that cannot be stored.

### 6.4 Latest values

**`get_volts(magnetometer)` → np.ndarray** returns the latest `(Vx, Vy, Vz)`, or NaN for each axis if nothing has been received. `magnetometer` is 1–16.

**`get_time(magnetometer)` → float** returns the box time of the latest message, or NaN.

**`live_draw(magnetometers=None, window_s=10, scale=None)`** draws the incoming waveforms in a scrolling matplotlib figure and blocks until the window is closed. One subplot per magnetometer, each with X, Y and Z over the last `window_s` seconds, against time before the newest message. Every message is drawn, not only the latest per refresh. The figure is redrawn every `LIVE_REFRESH_MS`.

| Argument | Type | Meaning |
|---|---|---|
| `magnetometers` | iterable of int | Magnetometers 1–16 to draw. Default: those enabled on the box (register 5) |
| `window_s` | float | Width of the time window, in s |
| `scale` | float | Optional Mag690 scale in V/µT (section 4.6). If given, plot µT; otherwise V |

- **Polling:** it calls `start()` if polling is not running and leaves it running afterwards, since `stop()` closes the data socket. Recording is not affected.
- **Raises:** `ValueError` if no magnetometer is given or enabled, or a number is outside 1–16.

### 6.5 Configuration (apply with `toggle_reset()`)

**`set_magnetometers(magnetometers)`** enables only the listed magnetometers.
- `magnetometers`: iterable of int, 1–16.
- Raises `ValueError` if the list is empty or a number is outside 1–16.

**`set_sample_rate(rate_hz, drive_freq_hz=None)` → (rate, gain)** selects the largest rate code (lowest noise) that gives at least `rate_hz` for the slowest enabled magnetometer.
- **What it sets:** sinc5+sinc1 and enhanced filter off. It uses the enable mask and settle delay currently in the registers, so set those first.
- **Mains notches:** the choice ignores them; use `set_rate` directly for mains rejection.

| Argument / return | Type | Meaning |
|---|---|---|
| `rate_hz` | float | Target message rate per magnetometer, Hz |
| `drive_freq_hz` | float | Optional frequency of the measured field. Requires `rate_hz > 2 × drive_freq_hz` |
| `rate` | float | Message rate of the slowest enabled magnetometer with the chosen code, Hz |
| `gain` | float or None | `filter_gain(code, drive_freq_hz)`; None if no drive frequency was given |

Raises `ValueError` in three cases: no magnetometer is enabled; `rate_hz` is outside the reachable range (the message states the range); or `rate_hz ≤ 2 × drive_freq_hz`.

**`set_rate(val)`** writes register 3.
- `val`: rate code 0–22 (section 5.3). OR it with `0x80000000` to select sinc3.
- Writing the register overwrites the sinc3 bit, so include that bit every time sinc3 is wanted.

**`set_filter(val)`** sets the enhanced 50/60 Hz post-filter (register 2). `val`: 0 (off), 2, 3, 5 or 6 (section 5.5). Requires sinc5+sinc1.

**`set_delay(val)`** sets the settle delay code 0–7 (register 4, section 5.6).

**`set_bitmask(val)`** writes the raw enable mask (register 5). `val`: 0x0000–0xFFFF, where bit k enables magnetometer k+1. 0 disables everything.

**`toggle_reset()`** pulses the ADC soft reset, so that registers 1–5 take effect. The first message per magnetometer afterwards may combine values from before and after; wait briefly before `start_record()`.

### 6.6 Readback properties (one register read each)

| Property | Type | Meaning |
|---|---|---|
| `rate` | int | Rate code, register 3 bits [4:0] |
| `sinc3` | bool | True if sinc3 is selected (register 3 bit 31) |
| `enhanced_filter` | int | Raw register 2: bit 31 = enable, bits [2:0] = filter. E.g. `0x80000006` for filter 6 |
| `delay` | int | Settle delay code, register 4 |
| `bitmask` | int | Enable mask, register 5 |
| `magnetometers` | list of int | Enabled magnetometers, 1–16 |

### 6.7 Low-level register access

**`write_msg(addr, data)` → int** writes control register `addr` (0–5) and returns the read-back value. Raises `IOError` if the box replies with an error, and `TimeoutError` if it does not reply within `COMMAND_TIMEOUT_MS` (2 s). After a timeout, the next request works normally.

**`read_msg(addr)` → int** reads control register `addr` (0–5). Raises `IOError` and `TimeoutError` like `write_msg`.

All setters, readback properties and `save_waveforms` use these two methods, so they can also raise `TimeoutError`.

| Addr | Register |
|---|---|
| 0 | ADC soft reset |
| 1 | SINC3_MAP: direct sinc3 decimation mode. No wrapper; see `ETHERNET_INTERFACE.md` §5.6 |
| 2 | Enhanced filter |
| 3 | Rate code and sinc3 bit |
| 4 | Settle delay |
| 5 | Magnetometer enable mask |

### 6.8 Module functions

**`message_rate(rate_code, bitmask, delay_code=0)` → float** returns the expected message rate (Hz) of the slowest enabled magnetometer, for sinc5+sinc1 without the enhanced filter. Raises `ValueError` if `bitmask` enables nothing.

**`filter_gain(rate_code, frequency_hz)` → float** returns the amplitude response (0–1) of sinc5+sinc1 to a sinusoid:

```
|sin(πf·32/1 MHz) / (32·sin(πf/1 MHz))|^5 × |sin(πfD/31250) / (D·sin(πf/31250))|,   D = 31250 / notch
```

Raises `ValueError` if `frequency_hz ≤ 0`.

**`load_waveforms(filename)` → (waveforms, settings, metadata)** reads a file written by `save_waveforms`.
- `waveforms`: same layout as `stop_record()`.
- `settings`: dict with `rate`, `sinc3`, `enhanced_filter`, `delay`, `bitmask`.
- `metadata`: dict. Scalars come back as Python scalars, sequences as arrays.

**`raw_to_voltage(val)` → float or array** converts 24-bit offset-binary ADC codes to volts at the ADC input: `(val / 2^23 − 1) × 25 V`.

### 6.9 Constants

| Name | Meaning |
|---|---|
| `WAVEFORM_COLUMNS` | Column names of the waveform arrays |
| `SINC5_SINC1_ODR`, `SINC5_SINC1_SETTLE`, `SINC5_SINC1_NOTCH` | Per rate code: single-channel rate (SPS), settling time (s), notch (Hz) |
| `SETTLE_DELAYS` | Delay in seconds per settle delay code |
| `ADC_CHANNEL_MAGS` | Magnetometer (1–16) on each channel of each ADC; must match `adc_map` in `mzmq.c` |
| `MODULATOR_FREQUENCY`, `SINC5_DECIMATION`, `SINC5_RATE` | 1 MHz, 32, 31.25 kHz |
| `VOLTAGE_REFERENCE` | 2.5 V internal reference |
| `COMMAND_TIMEOUT_MS` | Reply timeout for register reads and writes, 2000 ms |
| `LIVE_REFRESH_MS` | Time between figure updates in `live_draw`, 100 ms |
| `NPZ_EXTENSIONS`, `HDF5_EXTENSIONS` | Accepted file extensions |

---

## 7. File format

Both formats store the same names.

| Name | Content |
|---|---|
| `mag_<n>` | (n_samples, 5) float64 array for magnetometer n, with columns `WAVEFORM_COLUMNS` |
| `columns` | The column names |
| `setting_<name>` | `rate`, `sinc3`, `enhanced_filter`, `delay`, `bitmask` at save time |
| `meta_<name>` | Each entry of `metadata` |

| | `.npz` | `.h5` / `.hdf5` |
|---|---|---|
| How stored | `np.savez_compressed`: settings and metadata are arrays | gzip + byte-shuffle datasets; settings and metadata are root attributes |
| Size (measured, noisy test data) | ≈16.5 B per sample | ≈12.9 B per sample |
| Pros | No extra dependency; `np.load` | Smaller; can read part of a dataset; opens in MATLAB, ROOT, etc. |
| Cons | Whole file read into memory | Needs `h5py`; a crash during writing can corrupt the file |

For reference, a sample takes 40 B in memory. At 25 000 messages/s, one hour is about 1.5 GB as `.npz` or 1.2 GB as `.h5`. Real data may compress a little less than the test data.

---

## 8. Caveats

- **After the box boots**, the `mzmq` daemon enables all 16 magnetometers at rate code 0 (about 25 000 messages/s). Configure the box before recording.
- **Settings in files** are read when `save_waveforms` is called. If the configuration changed after the recording, the file shows the new one.
- **`stop()` closes the data socket**, so a stopped `FluxgateBox` cannot be restarted.
- **No over-range flag:** the AD4112 status byte, which would flag over- and under-range, is discarded on the box. Clipping only shows up as codes stuck at `0x000000` or `0xFFFFFF` (±25 V).
- **Absolute gain:** the ADC gain register uses the datasheet nominal value, not each device's factory calibration. Expect a small absolute gain error per ADC; calibrate against a reference field if absolute accuracy matters.
- **Channel mapping:** `ADC_CHANNEL_MAGS` follows the firmware (`mzmq.c`, `system_top.v`). This disagrees with `docs/adc_mapping.md` in the firmware repository. Check against the PCB if the rates you measure do not match `message_rate`.
