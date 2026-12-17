# Interface with the fluxgate box
# Derek Fujimoto
# July 2026

import zmq
import os
import struct
import numpy as np
import threading
import warnings
from collections import deque
import time # for debugging

VOLTAGE_REFERENCE = 2.5

# how long a register read/write waits for the box to reply before giving up
COMMAND_TIMEOUT_MS = 2000

# time between figure updates in live_draw
LIVE_REFRESH_MS = 100

# column order of the waveform arrays returned by stop_record and stored in files
WAVEFORM_COLUMNS = ("tx_counter", "time", "Vx", "Vy", "Vz")

# file extensions accepted by save_waveforms and load_waveforms
NPZ_EXTENSIONS = (".npz",)
HDF5_EXTENSIONS = (".h5", ".hdf5")

# sinc5+sinc1 timing per rate code 0-22 (AD4112 datasheet Table 6, see set_rate)
# single-channel output data rate, SPS
SINC5_SINC1_ODR = (31250, 31250, 31250, 31250, 31250, 31250, 15625, 10417,
                   5208, 2597, 1007, 504, 381, 200.3, 100.2, 59.52, 49.68,
                   20.01, 16.63, 10, 5, 2.5, 1.25)
# settling time after a channel switch, s
SINC5_SINC1_SETTLE = (161e-6, 161e-6, 161e-6, 161e-6, 161e-6, 161e-6, 193e-6,
                      225e-6, 321e-6, 385e-6, 993e-6, 1.99e-3, 2.63e-3,
                      4.99e-3, 9.99e-3, 16.8e-3, 20.13e-3, 49.98e-3, 60.13e-3,
                      0.1, 0.2, 0.4, 0.8)
# sinc1 notch frequency, Hz: nulls at every multiple of it
SINC5_SINC1_NOTCH = (31250, 31250, 31250, 31250, 31250, 31250, 15625, 10417,
                     5208, 3906, 1157, 539, 401, 206, 102, 59.98, 50, 20.06,
                     16.67, 10, 5, 2.5, 1.25)

# digital filter front end: modulator rate, Hz, and sinc5 decimation to 31.25 kSPS
MODULATOR_FREQUENCY = 1e6
SINC5_DECIMATION = 32
SINC5_RATE = MODULATOR_FREQUENCY / SINC5_DECIMATION

# post-channel-switch delay per settle delay code 0-7, s (see set_delay)
SETTLE_DELAYS = (0, 32e-6, 128e-6, 320e-6, 800e-6, 1.6e-3, 4e-3, 8e-3)

# magnetometer number (1-16) measured on each channel CH0-CH3 of each ADC,
# same as adc_map in mzmq.c (see set_bitmask)
ADC_CHANNEL_MAGS = ((2, 2, 1, 1), (3, 3, 2, 1), (4, 3, 4, 4),
                    (10, 10, 9, 9), (11, 11, 10, 9), (12, 11, 12, 12),
                    (6, 6, 5, 5), (7, 7, 6, 5), (8, 7, 8, 8),
                    (14, 14, 13, 13), (15, 15, 14, 13), (16, 15, 16, 16))

class FluxgateBox(object):
    """Read/write from fluxagate DAQ box

    Talks to the TUCAN fluxgate magnetometer readout (DE10-Nano) over ZeroMQ:
    a SUB socket on port 5555 receives the data stream, and a REQ socket on
    port 5556 reads and writes the control registers.

    Control register writes (filter, rate, delay, bitmask) are not applied to
    the ADCs until `toggle_reset` is called. All 12 ADCs share the same
    filter, rate and delay settings.

    Signal chain:
        Mag690 axis (+/-10 V) -> AD4112 /10 divider and buffer -> 4-channel
        mux -> sigma-delta modulator (1 MHz) -> sinc5+sinc1 or sinc3 filter
        -> optional 50/60 Hz post-filter

    Multiplexing:
        Each AD4112 measures up to 4 axes through one modulator and filter.
        After every channel switch the filter must settle before it outputs a
        valid result, so the per-axis update rate is set by the settling time
        t_settle, not by the single-channel output data rate (ODR):

            f_axis = 1 / (N * (t_settle + t_delay))   for N >= 2 channels
            f_axis = single-channel ODR               for N = 1

        A magnetometer's message rate is the lowest f_axis of its three axes.
        Consequences:
            - Each axis integrates for ~t_settle but is sampled every
              N * (t_settle + t_delay), so there is effectively no anti-alias
              filtering. Content above f_axis/2 aliases into the band.
            - Mains interference is removed by placing filter notches on it
              (choice of rate code or enhanced filter), not by roll-off.
            - Noise is ~sqrt(N) worse than a dedicated channel at the same
              output rate.
            - The three axes in one message are not sampled simultaneously.
              The ADCs free-run on independent oscillators.
    """

    def __init__(self, ip="142.90.151.5", poll_ms=1):
        """
        Args:
            ip (str): ip address of DAQ box
            poll_ms (int): duration between message polls, in milliseconds

        Attributes:
            data (dict): latest message per magnetometer. Key: magnetometer
                number 1-16 (the device's 0-based mag_id + 1).
                Value: [tx_counter, time (s since device boot), status,
                Vx, Vy, Vz (V)].
        """

        # connect over ethernet
        context = zmq.Context()
        self.fcontext = context
        server = f"tcp://{ip}:5555"

        # connect for polling
        print(f"Connecting via ZMQ to {ip}...", end='')
        socket = context.socket(zmq.SUB)
        socket.setsockopt_string(zmq.SUBSCRIBE, "")
        socket.connect(server)
        self.socket_sub = socket
        print("done")

        # socket for request (command channel is on its own port)
        self.socket_req = context.socket(zmq.REQ)
        # time out instead of blocking forever if a reply is lost; RELAXED and
        # CORRELATE let the next request go out after a timeout
        self.socket_req.setsockopt(zmq.RCVTIMEO, COMMAND_TIMEOUT_MS)
        self.socket_req.setsockopt(zmq.SNDTIMEO, COMMAND_TIMEOUT_MS)
        self.socket_req.setsockopt(zmq.REQ_RELAXED, 1)
        self.socket_req.setsockopt(zmq.REQ_CORRELATE, 1)
        self.socket_req.setsockopt(zmq.LINGER, 0)
        self.socket_req.connect(f"tcp://{ip}:5556")

        # init
        self.fmessage = None
        self.number_packets = 0
        self.data = {}

        # waveform recording: list of raw message tuples while recording, else None
        self._record = None

        # live drawing: dict magnetometer -> deque of data entries while
        # live_draw runs, else None
        self._live = None

        # guards _record and _live between poll and the record/draw methods
        self._record_lock = threading.Lock()

        # multithreaded polling
        self.interval = poll_ms/1000
        self._stop_event = threading.Event() # Signals the loop to exit.
        self._thread = None # Holds the background thread once started.

    def poll(self):
        """ask for latest message, unpack and save

        Drains all queued messages without blocking and keeps only the latest
        message for each magnetometer in `self.data`. Each message is 32 bytes,
        `<IIIIIIII` = (tx_counter, sec, nsec, status, mag_id, x, y, z).

        The timestamp is the device CLOCK_MONOTONIC_RAW (time since boot, not
        wall-clock time) at the moment the message was sent, not when the
        samples were taken.

        While recording (see `start_record`), every message is also appended
        to the record buffer unconverted. While `live_draw` runs, the
        converted messages of the drawn magnetometers are also appended to
        its rolling buffers.
        """

        # hold the lock for the whole drain so stop_record cannot take the
        # buffer mid-drain (one acquire per poll, not per message)
        with self._record_lock:
            record = self._record
            live = self._live

            # loop until the queue is fully drained - ensure that data is newest
            while True:
                try:
                    message = self.socket_sub.recv_multipart(flags=zmq.NOBLOCK)
                except zmq.Again: # queue empty; other socket errors propagate
                    break

                # unpack data
                (
                    tx_count,
                    time_sec,
                    time_nsec,
                    flags,
                    mag_id,
                    mag_x,
                    mag_y,
                    mag_z,
                ) = struct.unpack_from("<IIIIIIII", message[0], 0)

                # keep every message while recording; conversion is deferred
                # to stop_record to keep the per-message cost low
                if record is not None:
                    record.append((tx_count, time_sec, time_nsec, mag_id,
                                   mag_x, mag_y, mag_z))

                # save data, keyed by 1-based magnetometer number
                self.data[mag_id + 1] = [tx_count,
                                         time_sec+time_nsec*1e-9,
                                         flags,
                                         raw_to_voltage(mag_x),
                                         raw_to_voltage(mag_y),
                                         raw_to_voltage(mag_z)]

                # the entry is replaced, never modified, so it can be shared
                if live is not None and mag_id + 1 in live:
                    live[mag_id + 1].append(self.data[mag_id + 1])
                # if mag_id == 0 :
                #     print(f'{time.time()-time_sec+time_nsec*1e-9:.3f} {time_sec+time_nsec*1e-9:.3f} {mag_id}: {self.get_volts(mag_id)*10} uT', flush=True)

    def _run(self):
        """Loop that calls `poll` every `interval` seconds until stopped.

        Using `wait` (instead of `sleep`) lets `stop` interrupt the interval
        immediately, so shutdown does not block for up to `interval` seconds.
        """
        while not self._stop_event.is_set():
            self.poll()
            # Returns True if stopped during the wait, False on timeout.
            self._stop_event.wait(self.interval)

        # stop communication
        self.socket_sub.close()

    def start(self):
        """Start polling in a background daemon thread (non-blocking)."""
        assert self._thread is None, "Service is already running."
        assert not self.socket_sub.closed, \
            "stop() closed the data socket; create a new FluxgateBox"
        self._stop_event.clear()
        # daemon=True lets the program exit even if the thread is alive.
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        print("Starting polling")

    def stop(self):
        """Signal the background thread to stop and wait for it to finish."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def start_record(self):
        """Discard queued data and start keeping every received message.

        Everything already received but not yet polled (e.g. data from while
        the probe was moving) is dropped, and the record buffer starts empty.
        Calling this while recording restarts the recording. Call it after the
        probe has stopped and settled.

        Messages the device sent just before this call but that are still in
        flight (up to ~`poll_ms` worth with `start` running) can still end up
        in the record.

        Messages are collected by `poll`, so either `start` must be running or
        `poll` must be called often enough that the device's 256-message
        send queue does not overflow.
        """
        with self._record_lock:
            # drain and drop stale messages
            while True:
                try:
                    self.socket_sub.recv_multipart(flags=zmq.NOBLOCK)
                except zmq.Again: # queue empty; other socket errors propagate
                    break
            self._record = []

    def stop_record(self):
        """Stop recording and return the captured waveforms.

        The timestamps are the send times on the device and include polling
        jitter. The ADCs run on their own internal oscillators, so get the
        sample period from a linear fit of time against sample index rather
        than from individual timestamp differences.

        Returns:
            dict: key magnetometer number (1-16), value np.ndarray of shape
                (n, 5) with columns `WAVEFORM_COLUMNS`: tx_counter, time (s
                since device boot), Vx, Vy, Vz (V). Save with `save_waveforms`.

        Warns:
            UserWarning: if no messages were recorded, or if tx_counter has
                gaps, i.e. the device dropped messages because the host did
                not keep up.

        Raises:
            RuntimeError: if the polling thread from `start` has died, so
                nothing was being collected.
        """
        with self._record_lock:
            record, self._record = self._record, None
        assert record is not None, "stop_record called without start_record"
        if self._thread is not None and not self._thread.is_alive():
            raise RuntimeError("The polling thread has died (see its traceback "
                               "above); no data was collected")

        # columns: tx_count, sec, nsec, mag_id, x, y, z
        raw = np.array(record, dtype=np.int64).reshape(-1, 7)
        if len(raw) == 0:
            warnings.warn("No messages recorded: check that the box is streaming "
                          "and that polling is running")

        # tx_counter counts messages from all magnetometers; uint32 wraps
        if len(raw) > 1:
            counter_steps = np.diff(raw[:, 0]) % 2**32
            number_dropped = int(np.sum(counter_steps - 1))
            if number_dropped > 0:
                warnings.warn(f"{number_dropped} messages dropped by the "
                              f"device during recording ({len(raw)} received)")

        # split by magnetometer (1-based key) and convert to seconds and volts
        waveforms = {}
        for mag_id in np.unique(raw[:, 3]):
            mag_rows = raw[raw[:, 3] == mag_id]
            waveforms[int(mag_id) + 1] = np.column_stack((
                mag_rows[:, 0],
                mag_rows[:, 1] + mag_rows[:, 2]*1e-9,
                raw_to_voltage(mag_rows[:, 4:7]),
            ))
        return waveforms

    def save_waveforms(self, filename, waveforms, metadata=None):
        """Save waveforms from `stop_record`, the device settings and metadata to file.

        The file type is chosen by the extension:

            .npz        numpy compressed archive. No extra dependency, loads
                        with np.load. The whole file is read into memory and
                        cannot be appended to.
            .h5, .hdf5  HDF5 with gzip and byte-shuffle compression, usually
                        smaller. Datasets can be read in part (slicing), and
                        the file opens in MATLAB, ROOT, etc. Needs h5py.

        Layout (both types): one (n, 5) float64 array per magnetometer named
        `mag_<n>` (n = magnetometer number 1-16), the column names, the
        settings rate, sinc3, enhanced_filter, delay and bitmask named
        `setting_<name>`, and the metadata named `meta_<name>`. In .npz these
        are arrays; in .h5 the settings and metadata are attributes of the
        root group. Read back with `load_waveforms`.

        The settings are read from the device when this is called, so the box
        must answer on port 5556, and they reflect the configuration at save
        time, not necessarily during the recording.

        Args:
            filename (str): output path ending in .npz, .h5 or .hdf5
            waveforms (dict): output of `stop_record`
            metadata (dict, optional): per-measurement values, e.g.
                {"position_mm": (x, y, z), "drive_freq_hz": 7.0}. Keys are
                str; values are numbers, bools, strings or numeric sequences.
        """
        extension = os.path.splitext(filename)[1].lower()
        assert extension in NPZ_EXTENSIONS + HDF5_EXTENSIONS, \
            f"Unsupported file extension '{extension}' for {filename}; " \
            f"use one of {NPZ_EXTENSIONS + HDF5_EXTENSIONS}"

        # only plain types, so .npz loads without pickle and h5py can store them
        metadata = {} if metadata is None else metadata
        for name, value in metadata.items():
            assert isinstance(name, str), f"Metadata key {name!r} must be a str"
            assert np.asarray(value).dtype.kind in "biufcU", \
                f"Metadata '{name}' = {value!r} must be a number, bool, string " \
                f"or numeric sequence"

        settings = {"rate": self.rate,
                    "sinc3": self.sinc3,
                    "enhanced_filter": self.enhanced_filter,
                    "delay": self.delay,
                    "bitmask": self.bitmask}

        # settings and metadata stored under the same names in both formats
        attributes = {f"setting_{name}": value for name, value in settings.items()}
        attributes.update({f"meta_{name}": value for name, value in metadata.items()})

        if extension in NPZ_EXTENSIONS:
            arrays = {f"mag_{magnetometer}": wave for magnetometer, wave in waveforms.items()}
            arrays["columns"] = np.array(WAVEFORM_COLUMNS)
            arrays.update(attributes)
            np.savez_compressed(filename, **arrays)
        else:
            import h5py # only needed for HDF5
            with h5py.File(filename, "w") as h5file:
                for magnetometer, wave in waveforms.items():
                    h5file.create_dataset(f"mag_{magnetometer}", data=wave,
                                          compression="gzip", shuffle=True)
                h5file.attrs["columns"] = list(WAVEFORM_COLUMNS)
                for name, value in attributes.items():
                    # h5py cannot store numpy unicode arrays, but stores lists of str
                    if isinstance(value, np.ndarray) and value.dtype.kind == "U":
                        value = value.tolist()
                    h5file.attrs[name] = value

    def live_draw(self, magnetometers=None, window_s=10, scale=None):
        """Draw the incoming waveforms in a scrolling figure until it is closed.

        One subplot per magnetometer, each with its X, Y and Z traces over the
        last `window_s` seconds, against time before the newest message. All
        messages are drawn, not only the latest per refresh, so the traces
        show the waveform at the full message rate. Blocks until the window
        is closed.

        Starts the polling thread (`start`) if it is not running and leaves
        it running afterwards, because `stop` closes the data socket for
        good. Recording with `start_record` / `stop_record` is not affected.

        Needs matplotlib with an interactive backend.

        Args:
            magnetometers (iterable of int, optional): magnetometer numbers
                1-16 to draw. Default: those enabled on the box (register 5).
            window_s (float): width of the time window, in s
            scale (float, optional): Mag690 scale in V/uT (e.g. 0.1 for the
                +/-100 uT range). If given, plot the field in uT; otherwise
                plot volts at the ADC input.

        Raises:
            ValueError: if no magnetometer is given or enabled, or a number is
                outside 1-16
        """
        import matplotlib.pyplot as plt # only needed for live drawing
        from matplotlib.animation import FuncAnimation

        magnetometers = self.magnetometers if magnetometers is None else list(magnetometers)
        if not magnetometers:
            raise ValueError("No magnetometers to draw: none given and none enabled on the box")
        invalid = [number for number in magnetometers if number not in range(1, 17)]
        if invalid:
            raise ValueError(f"Magnetometer numbers {invalid} are outside 1-16")

        # one rolling buffer per magnetometer, long enough to hold window_s at
        # the fastest rate it can reach (enabled alone, rate code 0)
        buffers = {magnetometer: deque(maxlen=int(np.ceil(
                       window_s * message_rate(0, 1 << (magnetometer - 1)))))
                   for magnetometer in magnetometers}
        with self._record_lock:
            self._live = buffers
        if self._thread is None:
            self.start()

        if scale is None:
            conversion, unit = 1, "V"
        else:
            conversion, unit = 1 / scale, "µT"

        # columns of the entries in self.data, as stored in the buffers
        time_column = 1
        voltage_columns = (3, 4, 5)

        figure, axes = plt.subplots(len(magnetometers), 1, sharex=True, squeeze=False,
                                    figsize=(10, 1 + 2.5 * len(magnetometers)))
        axes = axes[:, 0]
        lines = {}
        for axis, magnetometer in zip(axes, magnetometers):
            lines[magnetometer] = [axis.plot([], [], label=axis_name)[0]
                                   for axis_name in "XYZ"]
            axis.set_ylabel(f"mag {magnetometer} ({unit})")
        axes[0].legend(loc="upper left")
        axes[-1].set_xlabel("Time before latest message (s)")
        axes[-1].set_xlim(-window_s, 0)

        def update(frame):
            """FuncAnimation callback: redraw all traces from the buffers."""
            # copy under the lock (fast) and convert outside it, so poll is
            # not held up long enough for the box's queue to overflow
            with self._record_lock:
                snapshots = {magnetometer: list(buffer)
                             for magnetometer, buffer in buffers.items()}
            entries = {magnetometer: np.array(snapshot, dtype=float).reshape(-1, 6)
                       for magnetometer, snapshot in snapshots.items()}

            if self._thread is None or not self._thread.is_alive():
                figure.suptitle("Polling thread has died: no new data (see traceback)",
                                color="red")

            # common time reference: the newest message of any magnetometer
            nonempty = [entry for entry in entries.values() if len(entry) > 0]
            if not nonempty:
                return
            latest_time = max(entry[-1, time_column] for entry in nonempty)

            for axis, magnetometer in zip(axes, magnetometers):
                time_s = entries[magnetometer][:, time_column] - latest_time
                in_window = time_s >= -window_s # buffer can span more than the window
                for line, column in zip(lines[magnetometer], voltage_columns):
                    line.set_data(time_s[in_window],
                                  entries[magnetometer][in_window, column] * conversion)
                axis.relim()
                axis.autoscale_view(scalex=False)

        # keep a reference: matplotlib stops an animation that is garbage-collected
        animation = FuncAnimation(figure, update, interval=LIVE_REFRESH_MS,
                                  cache_frame_data=False)
        try:
            plt.show()
        finally:
            with self._record_lock:
                self._live = None

    def get_volts(self, magnetometer):
        """Get latest fluxgate message in volts

        Convert to field with B [uT] = V / S, where S is the Mag690 scale
        (e.g. 0.1 V/uT for the +/-100 uT range).

        Args:
            magnetometer (int): magnetometer number, 1-16

        Returns:
            np.ndarray: (x, y, z) voltages at the ADC input, or NaN if no data
                has been received for this magnetometer.
        """
        try:
            return np.array([self.data[magnetometer][3],
                             self.data[magnetometer][4],
                             self.data[magnetometer][5]])
        except KeyError:
            return np.full(3, np.nan)

    def get_time(self, magnetometer):
        """Get the timestamp of the latest message.

        Args:
            magnetometer (int): magnetometer number, 1-16

        Returns:
            float: device time since boot in seconds, or NaN if no data has
                been received for this magnetometer.
        """
        try:
            return self.data[magnetometer][1]
        except KeyError:
            return np.nan

    @property
    def enhanced_filter(self):
        """int: raw register 2 (50/60 Hz post-filter). Bit 31 = enable, bits [2:0] = filter 2, 3, 5 or 6. See `set_filter`."""
        return self.read_msg(2)
    @property
    def rate(self):
        """int: output data rate code, register 3 bits [4:0] (0-22). See `set_rate`."""
        return self.read_msg(3) & 0x1F
    @property
    def delay(self):
        """int: settle delay code, register 4 (0-7). See `set_delay`."""
        return self.read_msg(4)
    @property
    def bitmask(self):
        """int: magnetometer enable mask, register 5. Bit k enables magnetometer k+1. See `set_bitmask`."""
        return self.read_msg(5) & 0xFFFF
    @property
    def magnetometers(self):
        """list: enabled magnetometer numbers (1-16), from register 5. See `set_magnetometers`."""
        bitmask = self.bitmask
        return [magnetometer for magnetometer in range(1, 17)
                if (bitmask >> (magnetometer - 1)) & 1]
    @property
    def sinc3(self):
        """bool: True if the sinc3 filter is selected (register 3 bit 31), else sinc5+sinc1. See `set_rate`."""
        return bool(self.read_msg(3) & 0x80000000)

    def set_filter(self, val):
        """Set the 50/60 Hz enhanced post-filter (register 2). Apply with `toggle_reset`.

        Adds a post-filter after sinc5+sinc1 that rejects 50 Hz +/- 1 Hz and
        60 Hz +/- 1 Hz simultaneously. The post-filter sets the output rate
        and has a long settling time, which lowers the per-axis update rate.
        Only valid with sinc5+sinc1, so sinc3 (register 3 bit 31) must be off.

        Per-axis rate assumes 4 channels per ADC (all magnetometers on) and
        no settle delay. Noise is in uV rms at the ADC input:

            val | output rate | t_settle | 50/60 Hz rejection | noise | per axis
            ----|-------------|----------|--------------------|-------|---------
             0  | disabled    |          |                    |       |
             2  | 27.27 SPS   | 36.67 ms | 47 dB              | 6.44  | 6.8 Hz
             3  | 25 SPS      | 40.0 ms  | 62 dB              | 6.09  | 6.25 Hz
             5  | 20 SPS      | 50.0 ms  | 85 dB              | 5.54  | 5.0 Hz
             6  | 16.667 SPS  | 60.0 ms  | 90 dB              | 5.38  | 4.2 Hz

        Use this when both 50 and 60 Hz are present or the mains frequency
        drifts. For 60 Hz only, rate code 15 without the post-filter gives a
        single notch at ~3x the update rate.

        Args:
            val (int): 0 to disable, or 2, 3, 5, 6. Values 1, 4 and 7 are invalid.
        """
        # bit 31 enables the filter, bits [2:0] select it
        self.write_msg(2, 0 if val == 0 else 0x80000000 | (val & 0x7))

    def set_rate(self, val):
        """Set the output data rate code and filter type (register 3). Apply with `toggle_reset`.

        Bits [4:0] set the decimation of the digital filter. A longer
        integration window lowers noise, moves the filter notches to lower
        frequencies, and lowers the update rate. Bit 31 selects the filter:

            0 = sinc5+sinc1: sinc5 decimates to 31.25 kSPS, then a boxcar
                (sinc1) averages D samples. Nulls at every multiple of the
                notch frequency 31250/D. At codes >= 9 it settles within one
                conversion (t_settle ~ 1/ODR), so it suits multiplexed use.
                The notch is not exactly the ODR; use the notch column.
            1 = sinc3: third-order sinc. Deeper, wider notches and steeper
                roll-off, tolerating off-frequency interference better, but
                needs 3 conversions to settle (t_settle = 3/ODR), so the
                multiplexed per-axis rate is ~1/3 of sinc5+sinc1. Best when an
                ADC has a single channel enabled. Cannot be combined with the
                enhanced filter.

        Per-axis rates assume 4 channels per ADC (all magnetometers on) and no
        settle delay. Noise is in uV rms at the ADC input; for the +/-100 uT
        Mag690 multiply by 0.01 to get nT rms.

                  |------------- sinc5+sinc1 --------------|------- sinc3 -------|
            code  | ODR (SPS) | t_settle | notch (Hz) | per axis | noise | t_settle | per axis | noise
            ------|-----------|----------|------------|----------|-------|----------|----------|------
             0-5  | 31250     | 161 us   | 31250      | 1553 Hz  | 106   | 97 us    | 2577 Hz  | 1035
             6    | 15625     | 193 us   | 15625      | 1295 Hz  | 94    | 193 us   | 1295 Hz  | 158
             7    | 10417     | 225 us   | 10417      | 1111 Hz  | 82    | 289 us   | 865 Hz   | 77
             8    | 5208      | 321 us   | 5208       | 779 Hz   | 62    | 577 us   | 433 Hz   | 50
             9    | 2597      | 385 us   | 3906       | 649 Hz   | 47    | 1.15 ms  | 217 Hz   | 34
             10   | 1007      | 993 us   | 1157       | 252 Hz   | 27    | 2.98 ms  | 84 Hz    | 22
             11   | 504       | 1.99 ms  | 539        | 126 Hz   | 21    | 5.95 ms  | 42 Hz    | 15
             12   | 381       | 2.63 ms  | 401        | 95 Hz    | 17    | 7.49 ms  | 33 Hz    | 13
             13   | 200.3     | 4.99 ms  | 206        | 50 Hz    | 13    | 14.98 ms | 16.7 Hz  | 10
             14   | 100.2     | 9.99 ms  | 102        | 25 Hz    | 8     | 29.95 ms | 8.3 Hz   | 7.3
             15   | 59.52     | 16.8 ms  | 59.98      | 14.9 Hz  | 7     | 50.02 ms | 5.0 Hz   | 6.2
             16   | 49.68     | 20.13 ms | 50         | 12.4 Hz  | 7     | 60 ms    | 4.2 Hz   | 5.3
             17   | 20.01     | 49.98 ms | 20.06      | 5.0 Hz   | 4     | 149.95 ms| 1.7 Hz   | 4.9
             18   | 16.63     | 60.13 ms | 16.67      | 4.2 Hz   | 4     | 180 ms   | 1.4 Hz   | 4.2
             19   | 10        | 100 ms   | 10         | 2.5 Hz   | 3.7   | 300 ms   | 0.83 Hz  | 3.7
             20   | 5         | 200 ms   | 5          | 1.25 Hz  | 3.4   | 600 ms   | 0.42 Hz  | 3.5
             21   | 2.5       | 400 ms   | 2.5        | 0.63 Hz  | 2.4   | 1.2 s    | 0.21 Hz  | 3.0
             22   | 1.25      | 800 ms   | 1.25       | 0.31 Hz  | 2.3   | 2.4 s    | 0.10 Hz  | 2.9

        Choosing a code:
            - 15 nulls 60 Hz and all its harmonics; 16 does the same for 50 Hz.
            - 19-22 null both 50 and 60 Hz and their harmonics.
            - >= 14 reaches the noise floor of a few uV.
            - 0-8 run faster than the filter can settle in one conversion:
              noise rises steeply and the rate is limited by t_settle.
            - 23-31 are reserved.

        Args:
            val (int): rate code 0-22, OR'd with 0x80000000 to select sinc3.
                Writing this register overwrites the sinc3 bit, so include it
                every time sinc3 is wanted.
        """
        self.write_msg(3, val)

    def set_sample_rate(self, rate_hz, drive_freq_hz=None):
        """Choose the rate code for a target message rate per magnetometer. Apply with `toggle_reset`.

        Picks the largest rate code (lowest noise) whose message rate for the
        slowest enabled magnetometer is at least `rate_hz`, given the
        magnetometer enable mask and settle delay currently in the registers
        (so call `set_magnetometers` and `set_delay` first). Selects
        sinc5+sinc1 and disables the enhanced filter.

        The choice ignores mains notches: for 60 Hz rejection use
        `set_rate(15)` instead (see `set_rate`).

        With a drive frequency, `rate_hz` must exceed twice that frequency
        (Nyquist). Each sample averages over its conversion window, which
        attenuates a sinusoid by the returned gain; divide fitted amplitudes
        by it. When the Nyquist check passes the gain is >= ~0.90.

        Args:
            rate_hz (float): target message rate per magnetometer, in Hz
            drive_freq_hz (float, optional): frequency of the measured field

        Returns:
            tuple: (rate, gain)
                rate (float): expected message rate of the slowest enabled
                    magnetometer with the chosen code, in Hz
                gain (float or None): filter amplitude gain at
                    `drive_freq_hz` (see `filter_gain`), None if not given

        Raises:
            ValueError: if no magnetometer is enabled, `rate_hz` is outside the
                range reachable with the enabled magnetometers, or `rate_hz`
                is not above twice `drive_freq_hz`
        """
        if drive_freq_hz is not None and rate_hz <= 2 * drive_freq_hz:
            raise ValueError(f"Requested {rate_hz} Hz is not above twice the "
                             f"drive frequency {drive_freq_hz} Hz, so the "
                             f"signal would alias")

        bitmask = self.bitmask
        delay_code = self.delay & 0x7

        # rates decrease with code: code 0 is the fastest, 22 the slowest
        max_rate = message_rate(0, bitmask, delay_code)
        min_rate = message_rate(22, bitmask, delay_code)
        if not min_rate <= rate_hz <= max_rate:
            raise ValueError(f"Requested {rate_hz} Hz is outside the reachable "
                             f"range {min_rate:.3g}-{max_rate:.1f} Hz for "
                             f"bitmask 0x{bitmask:04X} and delay code {delay_code}")

        rate_code = max(code for code in range(len(SINC5_SINC1_ODR))
                        if message_rate(code, bitmask, delay_code) >= rate_hz)

        self.set_filter(0)
        self.set_rate(rate_code) # bit 31 clear: sinc5+sinc1

        gain = None if drive_freq_hz is None else filter_gain(rate_code, drive_freq_hz)
        return message_rate(rate_code, bitmask, delay_code), gain

    def set_delay(self, val):
        """Set the post-channel-switch settle delay (register 4). Apply with `toggle_reset`.

        After each channel switch the ADC waits this long before converting,
        to let the analog front end (divider, input buffer, PCB filtering)
        settle on the new input.

            code  | 0    | 1     | 2      | 3      | 4      | 5      | 6    | 7
            delay | 0 us | 32 us | 128 us | 320 us | 800 us | 1.6 ms | 4 ms | 8 ms

        The delay is dead time: it adds to every conversion in the sequence
        (t_settle + t_delay), lowering the per-axis rate without adding any
        averaging, and it worsens aliasing by shortening the duty cycle. For
        example, at rate code 10 with 4 channels, code 7 lowers the per-axis
        rate from 252 Hz to 27.8 Hz with no change in noise. It has no effect
        on an ADC with only one channel enabled.

        Leave at 0 unless a step on one axis leaks into the next channel in
        the sequence on the same ADC (crosstalk).

        Args:
            val (int): delay code 0-7
        """
        self.write_msg(4, val)

    def set_bitmask(self, val):
        """Set the magnetometer enable mask (register 5). Apply with `toggle_reset`.

        Disabled magnetometers have their ADC channels removed from the
        sequencer and produce no messages. Each group of 3 ADCs serves 4
        magnetometers, so disabling one raises the per-axis rate of the others
        that share its ADCs (fewer channels N per ADC).

        Channel map (ADC index 0-based):

            ADC | CH0 | CH1 | CH2 | CH3        ADC | CH0 | CH1 | CH2 | CH3
            ----|-----|-----|-----|-----       ----|-----|-----|-----|-----
             0  | Z2  | Y2  | Z1  | Y1          6  | Z6  | Y6  | Z5  | Y5
             1  | Z3  | Y3  | X2  | X1          7  | Z7  | Y7  | X6  | X5
             2  | X4  | X3  | Z4  | Y4          8  | X8  | X7  | Z8  | Y8
             3  | Z10 | Y10 | Z9  | Y9          9  | Z14 | Y14 | Z13 | Y13
             4  | Z11 | Y11 | X10 | X9         10  | Z15 | Y15 | X14 | X13
             5  | X12 | X11 | Z12 | Y12        11  | X16 | X15 | Z16 | Y16

        Magnetometers 4, 8, 12 and 16 sit entirely on one ADC (N = 3 when
        enabled alone). The others have Y and Z on one ADC and X on the next,
        so alone they run at N <= 2. Example: 0x0001 (magnetometer 1 only) at
        rate code 10 gives Y, Z at ~504 Hz and X at 1007 Hz, so messages
        arrive at ~504 Hz.

        Args:
            val (int): 0x0000-0xFFFF, bit k enables magnetometer k+1. 0 disables
                all channels and no data is streamed.
        """
        self.write_msg(5, val)

    def set_magnetometers(self, magnetometers):
        """Enable only the listed magnetometers (register 5). Apply with `toggle_reset`.

        Numbers are the 1-16 labels on the box, the same as the keys of the
        waveforms from `stop_record`. All listed magnetometers are recorded
        simultaneously.

        Magnetometers that share an ADC slow each other down (see
        `set_bitmask`). For the highest rate with several fluxgates, take one
        from each ADC group 1-4, 5-8, 9-12, 13-16 and avoid 4, 8, 12 and 16.
        Maximum message rates from `message_rate`:

            [1]          3106 Hz       [1, 5]          3106 Hz each
            [4]          2070 Hz       [1, 5, 9, 13]   3106 Hz each
            [1, 2]       1553 Hz each  all 16          1553 Hz each

        Args:
            magnetometers (iterable of int): magnetometer numbers, 1-16

        Raises:
            ValueError: if the list is empty or a number is outside 1-16
        """
        magnetometers = list(magnetometers)
        if not magnetometers:
            raise ValueError("No magnetometers given; at least one must be enabled")
        invalid = [number for number in magnetometers if number not in range(1, 17)]
        if invalid:
            raise ValueError(f"Magnetometer numbers {invalid} are outside 1-16")

        bitmask = 0
        for magnetometer in magnetometers:
            bitmask |= 1 << (int(magnetometer) - 1)
        self.set_bitmask(bitmask)

    def toggle_reset(self):
        """Pulse ADC_SOFT_RST (register 0) to latch registers 1-5 into the ADCs.

        The first message per magnetometer after a reset may combine values
        from before and after the reset, so it should be discarded.
        """
        self.write_msg(0, 1)
        self.write_msg(0, 0)

    def write_msg(self, addr, data):
        """Write a control register.

        Args:
            addr (int): control register address (0-5)
            data (int): unsigned 32-bit value to write

        Returns:
            int: value read back from the register after the write

        Raises:
            IOError: if the device replies with an error
            TimeoutError: if the device does not reply within
                `COMMAND_TIMEOUT_MS`
        """
        # request: (command, address, data)
        msg = struct.pack("<III", ord("w"), addr, data)
        try:
            self.socket_req.send(msg, 0)
            resp = self.socket_req.recv()
        except zmq.Again:
            raise TimeoutError(f"No reply from the box within {COMMAND_TIMEOUT_MS} ms "
                               f"writing register {addr}") from None

        # reply: ('r' = 114, value) on success, ('e',) on error
        msg = struct.unpack_from("<I", resp, 0)
        if msg[0] == 114:
            msg = struct.unpack_from("<I", resp, 4)
            return msg[0]
        else:
            raise IOError("Write Error")

    def read_msg(self, addr):
        """Read a control register.

        Args:
            addr (int): control register address (0-5)

        Returns:
            int: unsigned 32-bit register value

        Raises:
            IOError: if the device replies with an error
            TimeoutError: if the device does not reply within
                `COMMAND_TIMEOUT_MS`
        """
        # request: (command, address, unused)
        msg = struct.pack("<III", ord('r'), addr, 0)
        try:
            self.socket_req.send(msg, 0)
            resp = self.socket_req.recv()
        except zmq.Again:
            raise TimeoutError(f"No reply from the box within {COMMAND_TIMEOUT_MS} ms "
                               f"reading register {addr}") from None

        # reply: ('r' = 114, value) on success, ('e',) on error
        msg = struct.unpack_from("<I", resp, 0)
        if msg[0] == 114:
            return struct.unpack_from("<I", resp, 4)[0]
        else:
            raise IOError("Read Error")

# HELPER FUNCTIONS =======================================================
def message_rate(rate_code, bitmask, delay_code=0):
    """Expected message rate of the slowest enabled magnetometer.

    Valid for sinc5+sinc1 without the enhanced filter. Each ADC with N >= 2
    enabled channels updates each channel at 1 / (N * (t_settle + t_delay));
    with N = 1 it runs at the single-channel ODR. A magnetometer's message
    rate is the lowest rate among the ADCs measuring its axes.

    Args:
        rate_code (int): rate code 0-22 (see `FluxgateBox.set_rate`)
        bitmask (int): magnetometer enable mask, bit k = magnetometer k+1
        delay_code (int): settle delay code 0-7 (see `FluxgateBox.set_delay`)

    Returns:
        float: message rate in Hz

    Raises:
        ValueError: if no magnetometer is enabled in `bitmask`
    """
    if bitmask & 0xFFFF == 0:
        raise ValueError("No magnetometer enabled (bitmask is 0), so no data is streamed")

    mag_rates = {}
    for channel_mags in ADC_CHANNEL_MAGS:
        active_mags = [magnetometer for magnetometer in channel_mags
                       if (bitmask >> (magnetometer - 1)) & 1]
        number_active = len(active_mags)
        if number_active == 0:
            continue
        elif number_active == 1:
            adc_rate = SINC5_SINC1_ODR[rate_code] # no channel switching
        else:
            adc_rate = 1 / (number_active * (SINC5_SINC1_SETTLE[rate_code]
                                             + SETTLE_DELAYS[delay_code]))
        for magnetometer in active_mags:
            mag_rates[magnetometer] = min(mag_rates.get(magnetometer, np.inf), adc_rate)
    return min(mag_rates.values())

def filter_gain(rate_code, frequency_hz):
    """Amplitude response of the sinc5+sinc1 filter to a sinusoid.

    Product of the sinc5 stage (decimation 32 from the 1 MHz modulator) and
    the sinc1 boxcar averaging D = 31250 / notch samples:

        |sin(pi f 32 / 1 MHz) / (32 sin(pi f / 1 MHz))|^5
        * |sin(pi f D / 31250) / (D sin(pi f / 31250))|

    It is 0 at every multiple of the notch frequency (see `set_rate`).
    Divide amplitudes fitted to the recorded waveform by this gain.

    Args:
        rate_code (int): rate code 0-22 (see `FluxgateBox.set_rate`)
        frequency_hz (float): sinusoid frequency in Hz, > 0

    Returns:
        float: gain between 0 and 1

    Raises:
        ValueError: if `frequency_hz` is not positive
    """
    if frequency_hz <= 0:
        raise ValueError(f"Frequency must be positive, got {frequency_hz} Hz")

    sinc5_phase = np.pi * frequency_hz / MODULATOR_FREQUENCY
    sinc5_gain = abs(np.sin(SINC5_DECIMATION * sinc5_phase)
                     / (SINC5_DECIMATION * np.sin(sinc5_phase))) ** 5

    number_averaged = round(SINC5_RATE / SINC5_SINC1_NOTCH[rate_code])
    sinc1_phase = np.pi * frequency_hz / SINC5_RATE
    sinc1_gain = abs(np.sin(number_averaged * sinc1_phase)
                     / (number_averaged * np.sin(sinc1_phase)))
    return float(sinc5_gain * sinc1_gain)

def load_waveforms(filename):
    """Read a file written by `FluxgateBox.save_waveforms`.

    Args:
        filename (str): path ending in .npz, .h5 or .hdf5

    Returns:
        tuple: (waveforms, settings, metadata)
            waveforms (dict): key magnetometer number (1-16), value (n, 5)
                np.ndarray with columns `WAVEFORM_COLUMNS`, as returned by
                `stop_record`.
            settings (dict): device settings at save time (rate, sinc3,
                enhanced_filter, delay, bitmask).
            metadata (dict): the `metadata` passed to `save_waveforms`.
                Scalars are returned as Python scalars, sequences as arrays.
    """
    extension = os.path.splitext(filename)[1].lower()
    assert extension in NPZ_EXTENSIONS + HDF5_EXTENSIONS, \
        f"Unsupported file extension '{extension}' for {filename}; " \
        f"use one of {NPZ_EXTENSIONS + HDF5_EXTENSIONS}"

    # collect everything stored by name; both formats use the same names
    if extension in NPZ_EXTENSIONS:
        with np.load(filename) as npz_file:
            stored = {key: npz_file[key] for key in npz_file.files}
    else:
        import h5py # only needed for HDF5
        with h5py.File(filename, "r") as h5file:
            stored = {key: h5file[key][()] for key in h5file}
            stored.update(h5file.attrs)

    waveforms = {}
    settings = {}
    metadata = {}
    for key, value in stored.items():
        if key.startswith("mag_"):
            waveforms[int(key[4:])] = value
            continue

        # 0-d values to Python scalars, sequences stay arrays
        value = np.asarray(value)
        value = value.item() if value.ndim == 0 else value
        if key.startswith("setting_"):
            settings[key[len("setting_"):]] = value
        elif key.startswith("meta_"):
            metadata[key[len("meta_"):]] = value
    return waveforms, settings, metadata

def raw_to_voltage(val):
    """Convert a 24-bit offset-binary ADC code to input voltage.

    Args:
        val (int): ADC code in the low 24 bits (0x800000 = 0 V)

    Returns:
        float: voltage at the AD4112 input in V (code range spans +/-25 V
            because of the on-chip /10 divider)
    """
    # When the ADC is configured for bipolar operation, the output
    # code is offset binary with a negative full-scale voltage resulting
    # in a code of 000 … 000, a zero differential input voltage resulting in
    # a code of 100 … 000, and a positive full-scale input voltage
    # resulting in a code of 111 … 111. The output code for any
    # analog input voltage can be represented as
    # Code = 2^(N – 1) × ((VIN × 0.1)/VREF) + 1)
    # N = 24, Vin = input voltage, Vref = reference voltage (internal 2.5V)
    return (((val / 8388608) - 1) * VOLTAGE_REFERENCE) / 0.1
