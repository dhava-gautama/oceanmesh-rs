"""Coastal mesh size functions (OceanMesh2D-style EdgeFx)."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import _core
from .geodata import GeoData, _normalize_planar_polygons


class EdgeFx:
    """Build and evaluate a gradient-limited coastal mesh size function.

    Parameters mirror the core OceanMesh2D edge-function options:

    ``h0``
        Minimum target edge length in metres (also the grid spacing by default).
    ``max_el``
        Maximum target edge length in metres.
    ``dis``
        Shoreline-distance growth rate (``h = h0 + dis * |distance|``).
    ``wl``
        Number of elements per local wavelength (M2 period by default).
    ``slp``
        Number of elements per topographic length scale
        (``h = 2*pi/slp * depth / |grad z|``).
    ``fs``
        Number of elements across a medial-axis feature width. Negative values
        choose the feature-size count automatically.
    ``ch``
        Horizontal-to-vertical aspect ratio for explicit channel polylines.
    """

    def __init__(
        self,
        geodata: GeoData,
        *,
        h0: float,
        max_el: float | None = None,
        dis: float | None = None,
        fs: float | None = None,
        wl: float | None = None,
        slp: float | None = None,
        ch: float | None = None,
        min_el_ch: float = 100.0,
        period: float | None = None,
        grade: float = 0.20,
        grid_spacing: float | None = None,
        max_iter: int = 0,
        dt: float | None = None,
        min_cr: float = 0.0,
        max_cr: float = 0.5,
        slope_smooth: int = 2,
        channel_buffer: float | None = None,
        channels: list[Any] | None = None,
        feature_grade: float | None = None,
        sanitize_fill: float | None = None,
    ) -> None:
        if not np.isfinite(h0) or h0 <= 0.0:
            raise ValueError("h0 must be positive and finite")
        if max_el is not None and (not np.isfinite(max_el) or max_el < h0):
            raise ValueError("max_el must be finite and >= h0")
        if not np.isfinite(grade) or grade < 0.0:
            raise ValueError("grade must be finite and non-negative")
        spacing = float(grid_spacing) if grid_spacing is not None else float(h0)
        if not np.isfinite(spacing) or spacing <= 0.0:
            raise ValueError("grid_spacing must be positive and finite")
        if (
            wl is not None or slp is not None or ch is not None or dt is not None
        ) and not geodata.has_elevation:
            raise ValueError("wavelength/slope/channel/CFL sizing requires bathymetry in GeoData")

        self.geodata = geodata
        self.h0 = float(h0)
        self.max_el = None if max_el is None else float(max_el)
        self.grade = float(grade)
        self.spacing = spacing
        self.period = period
        self._components: dict[str, _core.SizeGrid] = {}
        self._base_grid = _core.SizeGrid.from_bounds(*geodata.bounds, spacing)

        elev_values = geodata.elevation_grid(self._base_grid)
        self._elev_grid: _core.SizeGrid | None = None
        if elev_values is not None:
            self._elev_grid = _core.SizeGrid(self._base_grid.x(), self._base_grid.y(), elev_values)

        if dis is not None:
            self._components["dis"] = self._base_grid.shoreline_distance(
                geodata.polygons_flat, self.h0, float(dis), self.max_el
            )
        if wl is not None:
            assert self._elev_grid is not None
            self._components["wl"] = self._base_grid.wavelength(
                self._elev_grid, float(wl), None if period is None else float(period)
            )
        if slp is not None:
            assert self._elev_grid is not None
            self._components["slp"] = self._base_grid.slope(
                self._elev_grid, float(slp), int(slope_smooth)
            )
        if fs is not None:
            fg = self.grade if feature_grade is None else float(feature_grade)
            self._components["fs"] = self._base_grid.feature_size(
                geodata.polygons_flat, self.h0, float(fs), fg
            )
        if ch is not None:
            if channels is None:
                raise ValueError("ch requires explicit `channels` polylines")
            assert self._elev_grid is not None
            flat_lines = [
                np.asarray(line, dtype=np.float64).reshape(-1).tolist() for line in channels
            ]
            buffer = (
                float(channel_buffer)
                if channel_buffer is not None
                else max(3.0 * float(min_el_ch), 2.0 * self.h0)
            )
            self._components["ch"] = self._base_grid.channel(
                self._elev_grid,
                flat_lines,
                float(ch),
                float(min_el_ch),
                buffer,
            )

        fill = (
            float(sanitize_fill)
            if sanitize_fill is not None
            else (self.max_el if self.max_el is not None else self.h0)
        )
        if not self._components:
            grid = self._base_grid.copy()
            grid.sanitize(float(sanitize_fill) if sanitize_fill is not None else self.h0)
        else:
            names = list(self._components)
            grid = self._components[names[0]].copy()
            for name in names[1:]:
                grid = grid.min_with(self._components[name])
            grid.sanitize(fill)

        _, grid_max, _ = grid.stats()
        upper = self.max_el if self.max_el is not None else max(self.h0, float(grid_max))
        grid.clamp_bounds(self.h0, max(upper, self.h0))
        self._max_iter = int(max_iter)
        self.gradient_iterations = int(grid.limit_gradient(self.grade, self._max_iter))

        if dt is not None:
            assert self._elev_grid is not None
            grid.limit_cfl(self._elev_grid, float(dt), float(min_cr), float(max_cr))

        self._grid = grid
        self.dt = None if dt is None else float(dt)
        self.min_cr = float(min_cr)
        self.max_cr = float(max_cr)
        self.params: dict[str, Any] = {
            "h0": self.h0,
            "max_el": self.max_el,
            "dis": dis,
            "fs": fs,
            "wl": wl,
            "slp": slp,
            "ch": ch,
            "min_el_ch": min_el_ch,
            "period": period,
            "grade": self.grade,
            "spacing": spacing,
            "dt": dt,
            "min_cr": min_cr,
            "max_cr": max_cr,
        }
        self._values_cache: np.ndarray | None = None

    @property
    def grid(self) -> _core.SizeGrid:
        """The underlying Rust sizing grid."""
        return self._grid

    @property
    def nx(self) -> int:
        return int(self._grid.nx)

    @property
    def ny(self) -> int:
        return int(self._grid.ny)

    @property
    def x(self) -> np.ndarray:
        return np.asarray(self._grid.x(), dtype=np.float64)

    @property
    def y(self) -> np.ndarray:
        return np.asarray(self._grid.y(), dtype=np.float64)

    @property
    def values(self) -> np.ndarray:
        if self._values_cache is None:
            self._values_cache = np.asarray(self._grid.values(), dtype=np.float64).reshape(
                self.ny, self.nx
            )
        return self._values_cache

    @property
    def elevation(self) -> np.ndarray | None:
        if self._elev_grid is None:
            return None
        return np.asarray(self._elev_grid.values(), dtype=np.float64).reshape(self.ny, self.nx)

    @property
    def component_names(self) -> list[str]:
        return list(self._components)

    def component(self, name: str) -> np.ndarray:
        if name not in self._components:
            raise KeyError(f"unknown edge-function component '{name}'")
        return np.asarray(self._components[name].values(), dtype=np.float64).reshape(
            self.ny, self.nx
        )

    def stats(self) -> dict[str, float]:
        vmin, vmax, mean = self._grid.stats()
        return {"min": float(vmin), "max": float(vmax), "mean": float(mean)}

    def sample(self, points: Any) -> Any:
        pts = np.asarray(points, dtype=np.float64)
        single = pts.ndim == 1
        flat = pts.reshape(-1, 2)
        vals = np.asarray(self._grid.interpolate(flat[:, 0], flat[:, 1]), dtype=np.float64)
        return float(vals[0]) if single else vals

    def __call__(self, points: Any) -> Any:
        return self.sample(points)

    def _clone_with_grid(self, grid: _core.SizeGrid) -> EdgeFx:
        obj = object.__new__(EdgeFx)
        obj.__dict__.update(self.__dict__)
        obj._grid = grid
        obj._values_cache = None
        return obj

    def blend(self, other: EdgeFx, weight: float) -> EdgeFx:
        """Linear blend with another EdgeFx on the same sizing grid."""
        grid = self._grid.blend(other.grid, float(weight))
        return self._clone_with_grid(grid)

    def nest_inside(self, nested: EdgeFx, mask: Any | None = None) -> EdgeFx:
        """Replace sizes inside a nested domain mask with another EdgeFx."""
        if isinstance(mask, GeoData):
            polygons_flat = mask.polygons_flat
        elif mask is None:
            polygons_flat = self.geodata.polygons_flat
        else:
            specs = _normalize_planar_polygons(mask)
            polygons_flat = [
                (ext.ravel().tolist(), [h.ravel().tolist() for h in holes]) for ext, holes in specs
            ]
        grid = self._grid.nest_inside(nested.grid, polygons_flat)
        return self._clone_with_grid(grid)

    def __repr__(self) -> str:
        stats = self.stats()
        active = ",".join(self.component_names) or "constant"
        return (
            f"EdgeFx(components=[{active}], h0={self.h0:g}, "
            f"min={stats['min']:.2f}, max={stats['max']:.2f})"
        )
