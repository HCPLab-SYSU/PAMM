"""Process memory evidence; missing GPU telemetry remains explicitly unknown."""
import os
import resource
import subprocess
import time
import threading
import xml.etree.ElementTree as ET


def gpu_bytes(xml, pid):
    found = []
    for gpu in ET.fromstring(xml).findall('gpu'):
        values = []
        for process in gpu.findall('./processes/process_info'):
            if process.findtext('pid') != str(pid):
                continue
            raw = (process.findtext('used_memory') or '').split()
            if len(raw) == 2 and raw[1] in ('KiB','MiB','GiB'):
                values.append(int(float(raw[0])*{'KiB':1024,'MiB':1024**2,'GiB':1024**3}[raw[1]]))
        if values:
            found.append(max(values))  # Some drivers list a C+G process twice.
    return sum(found) if found else None


def gpu_runtime(xml):
    """Retain driver/firmware evidence even when per-process memory is unavailable."""
    root = ET.fromstring(xml)
    return dict(driver_version=root.findtext('driver_version'),
                cuda_version=root.findtext('cuda_version'),
                devices=[dict(name=gpu.findtext('product_name'), uuid=gpu.findtext('uuid'),
                              gsp_firmware_version=gpu.findtext('gsp_firmware_version'))
                         for gpu in root.findall('gpu')])


class ResourceUsage:
    def __init__(self, interval=10):
        self.interval, self.last = interval, -float('inf')
        self.gpu_peak, self.gpu_samples, self.error = None, 0, None
        self.runtime = None
        self.lock = threading.Lock()

    def sample(self):
        with self.lock:
            return self._sample()

    def _sample(self):
        now = time.monotonic()
        if now-self.last >= self.interval:
            self.last = now
            try:
                output = subprocess.run(['nvidia-smi','-q','-x'],capture_output=True,text=True,
                                        timeout=3,check=True).stdout
                self.runtime = gpu_runtime(output)
                value = gpu_bytes(output,os.getpid())
                if value is not None:
                    self.gpu_peak = max(self.gpu_peak or 0,value)
                    self.gpu_samples += 1
                self.error = None if value is not None else 'process_memory_not_reported'
            except (OSError,subprocess.SubprocessError,ET.ParseError,ValueError) as exc:
                self.error = type(exc).__name__
        return dict(peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024,
                    sampled_peak_gpu_bytes=self.gpu_peak,gpu_valid_samples=self.gpu_samples,
                    gpu_sample_interval_seconds=self.interval,gpu_error=self.error,
                    gpu_runtime=self.runtime)
