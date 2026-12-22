"""Data model: an N-D array plus per-axis metadata.

Convention: ``data`` axes are ordered like NMRPipe's, last axis = the current
direct ("X") dimension that functions act on. Indirect dimensions in
hypercomplex (States) form carry a ``(2)`` axis right before the X axis, so a
2D FID has shape ``(n_t1, 2, n_t2)`` with ``[:,0]`` = cos, ``[:,1]`` = sin.
After ``di``/``tp`` the data become ordinary complex arrays again.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import numpy as np


@dataclass
class Axis:
    label: str = ""
    n: int = 0              # points currently held (complex points if complex)
    sw_hz: float = 0.0      # spectral width of the full FT window (Hz)
    obs_mhz: float = 0.0    # spectrometer frequency (MHz)
    car_ppm: float = 0.0    # carrier position (ppm)
    td: int = 0             # number of valid (acquired) complex points
    domain: str = "time"    # "time" or "freq"
    hi_ppm: float = 0.0     # ppm of point 0 (freq domain)
    dppm: float = 0.0       # ppm per point (positive; ppm falls with index)
    grpdly: float = 0.0

    def copy(self, **kw):
        return replace(self, **kw)

    @property
    def sw_ppm(self):
        return self.sw_hz / self.obs_mhz

    def ppm_to_pt(self, ppm: float) -> int:
        return int(round((self.hi_ppm - ppm) / self.dppm))

    def ppm_scale(self):
        return self.hi_ppm - self.dppm * np.arange(self.n)


@dataclass
class Spectrum:
    data: np.ndarray
    axes: list  # one Axis per *spatial* dimension, same order as data dims (X last)
    meta: dict = field(default_factory=dict)   # acquisition extras (e.g. 'te': temperature in K)

    @property
    def x(self) -> Axis:
        return self.axes[-1]

    def copy(self, **kw):
        d = dict(data=self.data.copy(), axes=[a.copy() for a in self.axes], meta=dict(self.meta))
        d.update(kw)
        return Spectrum(**d)
