"""Keeps long GPU jobs gentle on a laptop: duty-cycled steps and a temperature watchdog."""
from __future__ import annotations

import subprocess
import time


def gpu_status() -> tuple[float, float]:
    """(temperature C, power W) of GPU 0, or (nan, nan) if nvidia-smi is unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        t, p = (float(x) for x in out.split(","))
        return t, p
    except Exception:
        return float("nan"), float("nan")


class GpuGuard:
    """Call `after_step(step_seconds)` after each optimisation step.

    * duty: sleep `duty * step_seconds` after every step, which lowers average power draw;
    * every `check_every` steps the temperature is read; at `max_temp` or above training pauses
      until the GPU cools to `resume_temp`.
    """

    def __init__(self, max_temp: float = 80, resume_temp: float = 70, check_every: int = 20,
                 duty: float = 0.2, log=print):
        self.max_temp, self.resume_temp = max_temp, resume_temp
        self.check_every, self.duty, self.log = check_every, duty, log
        self.n = 0
        self.last = (float("nan"), float("nan"))

    def after_step(self, step_seconds: float) -> None:
        self.n += 1
        if self.duty > 0:
            time.sleep(min(self.duty * step_seconds, 2.0))
        if self.n % self.check_every:
            return
        temp, power = self.last = gpu_status()
        if temp == temp and temp >= self.max_temp:
            self.log(f"[guard] GPU at {temp:.0f}C ({power:.0f} W): pausing")
            t0 = time.time()
            while True:
                time.sleep(15)
                temp, power = gpu_status()
                if not (temp == temp) or temp <= self.resume_temp:
                    break
            self.log(f"[guard] resumed at {temp:.0f}C after {time.time() - t0:.0f}s")
