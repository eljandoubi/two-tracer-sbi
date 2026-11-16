# two-tracer-sbi

Does a second tracer of the same matter field sharpen the constraints on the amplitude and the
spectral index of its power spectrum, and does a learned posterior reach the exact forecast?

A periodic 2D box holds a Gaussian (or log-normal) matter field with power spectrum
$P(k) = A (k / k_0)^n$. Tracer 1 is galaxy-like (bias, shot noise). Tracer 2 is
intensity-mapping-like (its own bias, thermal noise, a smooth foreground residual). The two tracers
see the same matter field with a cross-correlation coefficient $r$ that is exact by construction.

The repository compares three things on the same simulator: closed-form Fisher forecasts, the exact
grid posterior of the Gaussian simulator, and a small conditional spline flow trained on maps or on
binned auto and cross spectra.

This file is completed as the code lands.
