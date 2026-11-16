"""Problem constants: box, prior, fiducial values, noise and foreground."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Problem:
    """One configuration of the two-tracer problem, in pixel units."""

    n_pix: int = 64
    a_range: tuple[float, float] = (0.6, 1.4)
    n_range: tuple[float, float] = (-1.75, -0.25)
    fid_a: float = 1.0
    fid_n: float = -1.0
    bias1: float = 1.5
    bias2: float = 1.0
    corr: float = 0.8
    noise1: float = 3.0
    noise2: float = 0.5
    fg_amp: float = 0.5
    fg_slope: float = 4.0
    noise_scale: float = 1.0

    @property
    def pivot(self) -> float:
        return self.n_pix / 8

    @property
    def shot(self) -> float:
        """Pixel variance of the white noise of tracer 1."""
        return self.noise1 * self.noise_scale

    @property
    def thermal(self) -> float:
        """Pixel variance of the white noise of tracer 2."""
        return self.noise2 * self.noise_scale

    @property
    def lo(self) -> tuple[float, float]:
        return (self.a_range[0], self.n_range[0])

    @property
    def hi(self) -> tuple[float, float]:
        return (self.a_range[1], self.n_range[1])

    def with_(self, **changes) -> "Problem":
        values = {**self.__dict__, **changes}
        return Problem(**values)
