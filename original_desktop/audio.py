import queue
import numpy as np
import sounddevice as sd

class MicStream:
    def __init__(self, device, sample_rate=16000, channels=1):
        self.device = device
        self.sample_rate = sample_rate
        self.channels = channels
        self.q = queue.Queue()
        self.stream = None

    def _callback(self, indata, frames, time, status):
        if status:
            print(status)
        self.q.put(indata[:, 0].copy())

    def start(self):
        self.stream = sd.InputStream(
            device=self.device,
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            callback=self._callback,
        )
        self.stream.start()

    def read(self, samples):
        chunks = []
        total = 0
        while total < samples:
            x = self.q.get()
            chunks.append(x)
            total += len(x)
        return np.concatenate(chunks)[:samples]

    def stop(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None

def process_audio(audio, gain=1.0, high_pass=False, noise_gate=False):
    """Apply safe software-side monitoring/classification enhancement."""
    x = np.asarray(audio, dtype=np.float32).copy()

    # Simple DC removal / high-pass style filter.
    if high_pass and len(x) > 1:
        y = np.empty_like(x)
        y[0] = x[0]
        alpha = 0.995
        for i in range(1, len(x)):
            y[i] = alpha * (y[i-1] + x[i] - x[i-1])
        x = y

    if noise_gate:
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        threshold = max(0.002, rms * 0.20)
        x[np.abs(x) < threshold] *= 0.12

    x *= float(np.clip(gain, 0.1, 8.0))
    return np.clip(x, -1.0, 1.0)

def level_metrics(audio):
    x = np.asarray(audio, dtype=np.float32)
    if len(x) == 0:
        return 0.0, 0.0
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    peak = float(np.max(np.abs(x)))
    return rms, peak

def list_input_devices():
    devices = sd.query_devices()
    result = []
    for i, d in enumerate(devices):
        if d["max_input_channels"] > 0:
            result.append((i, d["name"], d["max_input_channels"], d["default_samplerate"]))
    return result
