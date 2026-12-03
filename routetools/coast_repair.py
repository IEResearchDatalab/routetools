"""Repair land-crossing routes by detouring along a buffered coastline.

The land polygons are grown by a fixed clearance and simplified once (and
cached on disk).  A route that enters one of the grown polygons has the
crossing replaced by the shorter way round that polygon's boundary.  The
route keeps its number of waypoints, its endpoints, and the waypoints outside
the replaced window; detour vertices become waypoints, so each straight
segment of the repaired route lies on the original route or on the boundary.

Coordinates are planar ``(lon, lat)`` degrees, consistent with how
:class:`routetools.land.Land` checks segments.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LinearRing, LineString, MultiPolygon, Point, Polygon
from shapely.ops import substring, unary_union

__all__ = ["CoastRepair"]

# Detection uses polygons shrunk by this amount, so detours that run along
# a boundary (up to float rounding) are not themselves flagged as crossings.
_EDGE_TOL = 1e-4


def _polygons(geom) -> list[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    return [g for part in getattr(geom, "geoms", []) for g in _polygons(part)]


def _resample_keep_vertices(
    poly: np.ndarray, fixed: np.ndarray, n_seg: int
) -> np.ndarray | None:
    """Return ``n_seg + 1`` points along ``poly`` that include its fixed vertices.

    ``fixed`` marks vertices that must appear in the output (the first and
    last always do).  Between consecutive fixed vertices the points are
    spread uniformly in arc length along the polyline, and each such chain
    gets at least one segment.  Returns ``(points, pinned)``, where
    ``pinned`` marks the output points that came from ``fixed`` vertices,
    or ``None`` if ``n_seg`` is too small.
    """
    keep = np.concatenate([[True], np.any(np.diff(poly, axis=0) != 0, axis=1)])
    fixed = fixed.copy()
    # When a duplicate is dropped, carry its fixed flag to the kept copy.
    last_kept = 0
    for k in range(1, len(poly)):
        if keep[k]:
            last_kept = k
        else:
            fixed[last_kept] |= fixed[k]
    poly, pinned = poly[keep], fixed[keep]
    fixed = pinned.copy()
    fixed[0] = fixed[-1] = True
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(poly, axis=0).T))])
    anchors = np.flatnonzero(fixed)
    n_chain = len(anchors) - 1
    if n_chain < 1 or n_seg < n_chain:
        return None
    lengths = np.diff(s[anchors])
    extra = n_seg - n_chain
    share = lengths / max(lengths.sum(), 1e-300) * extra
    alloc = np.floor(share).astype(int)
    rem = extra - alloc.sum()
    alloc[np.argsort(share - alloc)[::-1][:rem]] += 1
    alloc += 1
    out = [poly[:1]]
    for k, m in enumerate(alloc):
        t = s[anchors[k]] + (np.arange(1, m + 1) / m) * lengths[k]
        out.append(
            np.stack([np.interp(t, s, poly[:, 0]), np.interp(t, s, poly[:, 1])], 1)
        )
        out[-1][-1] = poly[anchors[k + 1]]
    pinned_out = np.zeros(n_seg + 1, dtype=bool)
    pinned_out[np.concatenate([[0], np.cumsum(alloc)])] = pinned[anchors]
    return np.concatenate(out), pinned_out


class CoastRepair:
    """Route repair operator around clearance-grown land polygons.

    Parameters
    ----------
    land_geometry
        Shapely (multi)polygon of land, in ``(lon, lat)`` degrees.
    clearance : float
        Distance in degrees kept between a detour and the land.  Must be
        less than half the width of any strait that should remain open.
    ports : sequence of (lon, lat), optional
        Route endpoints.  A disk of ``port_radius`` around each is removed
        from the grown polygons so a route can leave a coastal port.
    port_radius : float
        Radius of those disks in degrees.
    """

    def __init__(
        self,
        land_geometry,
        clearance: float = 0.03,
        ports: Sequence[Sequence[float]] = (),
        port_radius: float = 0.1,
        *,
        _grown=None,
    ):
        self.clearance = float(clearance)
        if _grown is None:
            # Grow by 2c then simplify by c: every boundary edge stays >= c
            # from land.
            grown = unary_union(land_geometry).buffer(2 * self.clearance)
            grown = grown.simplify(self.clearance, preserve_topology=True)
            for lon, lat in ports:
                grown = grown.difference(Point(lon, lat).buffer(port_radius))
        else:
            grown = _grown
        self.geometry = grown
        self._polys = _polygons(grown)
        self._cores = [p.buffer(-_EDGE_TOL) for p in self._polys]
        self._tree = shapely.STRtree(self._cores)
        self.n_repaired = 0
        self.n_failed = 0

    # ------------------------------------------------------------------
    @classmethod
    def from_natural_earth(
        cls,
        lon_range: tuple[float, float],
        lat_range: tuple[float, float],
        clearance: float = 0.03,
        ports: Sequence[Sequence[float]] = (),
        port_radius: float = 0.1,
        ne_resolution: str = "10m",
        cache_dir: str | Path | None = "data/coastline_cache",
    ) -> CoastRepair:
        """Build from Natural Earth land, caching the grown polygons as WKB."""
        key = repr(
            (
                tuple(map(float, lon_range)),
                tuple(map(float, lat_range)),
                float(clearance),
                tuple(tuple(map(float, p)) for p in ports),
                float(port_radius),
                ne_resolution,
            )
        )
        name = f"coast_{hashlib.sha1(key.encode()).hexdigest()[:16]}.wkb"
        path = Path(cache_dir) / name if cache_dir is not None else None
        if path is not None and path.exists():
            grown = shapely.from_wkb(path.read_bytes())
            return cls(None, clearance, _grown=grown)

        import cartopy.io.shapereader as shpreader
        from shapely.affinity import translate
        from shapely.geometry import box
        from shapely.validation import make_valid

        reader = shpreader.Reader(
            shpreader.natural_earth(
                resolution=ne_resolution, category="physical", name="land"
            )
        )
        pad = 1.0
        clip = box(
            lon_range[0] - pad,
            lat_range[0] - pad,
            lon_range[1] + pad,
            lat_range[1] + pad,
        )
        shifts = [0.0, 360.0] if max(lon_range) > 180 else [0.0]
        parts = []
        for g in reader.geometries():
            if g is None or g.is_empty:
                continue
            g = make_valid(g)
            for s in shifts:
                gi = (translate(g, xoff=s) if s else g).intersection(clip)
                if not gi.is_empty:
                    parts.append(gi)
        obj = cls(unary_union(parts), clearance, ports, port_radius)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(shapely.to_wkb(obj.geometry))
        return obj

    # ------------------------------------------------------------------
    def crossings(self, curves: np.ndarray) -> np.ndarray:
        """Boolean mask, shape ``(W,)``: which routes enter a grown polygon."""
        lines = shapely.linestrings(np.asarray(curves, dtype=np.float64))
        idx_line, _ = self._tree.query(lines, predicate="intersects")
        mask = np.zeros(len(lines), dtype=bool)
        mask[idx_line] = True
        return mask

    def _detour(self, ring: LinearRing, a: Point, b: Point) -> np.ndarray:
        line = LineString(ring.coords)
        total = line.length
        sa, sb = line.project(a), line.project(b)
        fwd = (sb - sa) % total
        doubled = LineString(np.concatenate([ring.coords, ring.coords[1:]]))
        if fwd <= total - fwd:
            arc = substring(doubled, sa, sa + fwd)
            coords = np.asarray(arc.coords)
        else:
            arc = substring(doubled, sb, sb + (total - fwd))
            coords = np.asarray(arc.coords)[::-1]
        return coords

    def _repair_once(
        self, p: np.ndarray, pinned: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Remove the earliest polygon crossing; ``None`` if it cannot.

        ``pinned`` marks waypoints placed by earlier detours; they keep their
        position so later splices cannot cut their corners.
        """
        segs = shapely.linestrings(np.stack([p[:-1], p[1:]], axis=1))
        seg_idx, poly_idx = self._tree.query(segs, predicate="intersects")
        if len(seg_idx) == 0:
            return p, pinned
        first = int(seg_idx.min())
        poly_id = int(poly_idx[seg_idx == first][0])
        hits = seg_idx[poly_idx == poly_id]
        i0, i1 = first, int(hits.max())
        core = self._cores[poly_id]
        if core.contains(Point(p[0])) or core.contains(Point(p[-1])):
            return None  # endpoint inside a grown polygon
        poly = self._polys[poly_id]
        rings = [poly.exterior, *poly.interiors]

        def boundary_hit(seg_i: int, from_pt: np.ndarray) -> tuple[Point, int]:
            seg = LineString([p[seg_i], p[seg_i + 1]])
            best = None
            for r_id, ring in enumerate(rings):
                inter = seg.intersection(ring)
                for q in getattr(inter, "geoms", [inter]):
                    if q.is_empty:
                        continue
                    for c in np.asarray(
                        q.coords if hasattr(q, "coords") else q.exterior.coords
                    ):
                        d = np.hypot(*(c - from_pt))
                        if best is None or d < best[0]:
                            best = (d, Point(c), r_id)
            if best is None:  # segment interior touches only via tolerance
                r_id = int(np.argmin([r.distance(Point(from_pt)) for r in rings]))
                pt = rings[r_id].interpolate(rings[r_id].project(Point(from_pt)))
                return pt, r_id
            return best[1], best[2]

        a, ra = boundary_hit(i0, p[i0])
        b, rb = boundary_hit(i1, p[i1 + 1])
        if ra != rb:
            return None
        detour = self._detour(rings[ra], a, b)

        # Splice into a window [j0, j1] of waypoints, widened until the
        # window has enough segments to keep every detour vertex.
        j0, j1 = i0, i1 + 1
        n = len(p)
        while True:
            head, tail = p[j0 : i0 + 1], p[i1 + 1 : j1 + 1]
            poly_line = np.concatenate([head, detour, tail])
            fixed = np.concatenate(
                [
                    pinned[j0 : i0 + 1],
                    np.ones(len(detour), dtype=bool),
                    pinned[i1 + 1 : j1 + 1],
                ]
            )
            new = _resample_keep_vertices(poly_line, fixed, j1 - j0)
            if new is not None:
                out, out_pinned = p.copy(), pinned.copy()
                out[j0 : j1 + 1], out_pinned[j0 : j1 + 1] = new
                return out, out_pinned
            if j0 == 0 and j1 == n - 1:
                return None
            grow = max(1, (j1 - j0) // 2)
            j0, j1 = max(0, j0 - grow), min(n - 1, j1 + grow)

    def repair(self, curve: np.ndarray, max_iter: int = 50) -> np.ndarray:
        """Return ``curve`` (shape ``(L, 2)``) with all crossings detoured.

        If a crossing cannot be repaired the route is returned unchanged
        (and counted in ``n_failed``); the caller's land penalty still
        applies to it.
        """
        p = np.asarray(curve, dtype=np.float64)
        pinned = np.zeros(len(p), dtype=bool)
        for _ in range(max_iter):
            res = self._repair_once(p, pinned)
            if res is None:
                self.n_failed += 1
                return np.asarray(curve, dtype=np.float64)
            if res[0] is p:
                return p
            p, pinned = res
        self.n_failed += 1
        return np.asarray(curve, dtype=np.float64)

    def __call__(self, curves: np.ndarray) -> np.ndarray:
        """Repair a batch of routes, shape ``(W, L, 2)`` or ``(L, 2)``."""
        arr = np.asarray(curves, dtype=np.float64)
        single = arr.ndim == 2
        if single:
            arr = arr[None]
        out = arr.copy()
        for w in np.flatnonzero(self.crossings(arr)):
            out[w] = self.repair(arr[w])
            self.n_repaired += 1
        return out[0] if single else out
