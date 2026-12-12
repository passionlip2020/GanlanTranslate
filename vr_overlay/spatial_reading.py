"""Geometry for passive spatial reading. Angles are in degrees, badge bounds in texels."""

from dataclasses import dataclass

import numpy as np


def _unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def _angle(a, b):
    # The half-chord formula remains accurate even for sub-pixel angles.
    return np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(_unit(a) - _unit(b), axis=-1) / 2, 0, 1)))


@dataclass(frozen=True)
class CardGeometry:
    quads: np.ndarray
    centers: np.ndarray
    areas: np.ndarray
    tiny_edges: np.ndarray
    glyph_uv: np.ndarray
    texture_size: tuple

    @classmethod
    def from_cards(cls, quads, texture_size, edge_lengths, card_heights, font_sizes):
        quads = np.asarray(quads, dtype=float).reshape(-1, 4, 2)
        centers = quads.mean(axis=1)
        x, y = quads.transpose(2, 0, 1)
        areas = abs((x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1)).sum(axis=1)) / 2
        down = (quads[:, 2] + quads[:, 3] - quads[:, 0] - quads[:, 1]) / 2
        glyph_uv = down * (np.asarray(font_sizes) / np.maximum(card_heights, 1))[:, None]
        return cls(quads, centers, areas, np.any(np.asarray(edge_lengths).reshape(-1, 4) < 8, axis=1),
                   glyph_uv, texture_size)


@dataclass(frozen=True)
class Badge:
    x: int
    y: int
    rx: int
    ry: int
    members: tuple


@dataclass
class BadgeLayout:
    slots: np.ndarray
    badges: tuple
    centers_uv: np.ndarray
    owners: np.ndarray


@dataclass
class ReadingView:
    cards: CardGeometry
    plane: object
    eye: np.ndarray
    distance: np.ndarray
    short_angle: np.ndarray
    glyph_angle: np.ndarray
    small: np.ndarray
    layout: BadgeLayout
    rays: np.ndarray

    @property
    def badges(self):
        return self.layout.badges

    @classmethod
    def measure(cls, cards, plane, head, previous=False, previous_layout=None):
        eye = head[:3, 3].copy()
        vectors = (plane.local_to_world(cards.quads.reshape(-1, 2)) - eye).reshape(-1, 4, 3)
        centers = plane.local_to_world(cards.centers) - eye
        short = _angle(vectors, np.roll(vectors, -1, axis=1)).min(axis=1)
        glyph = _angle(plane.local_to_world(cards.centers - cards.glyph_uv / 2) - eye,
                       plane.local_to_world(cards.centers + cards.glyph_uv / 2) - eye)
        small = cards.tiny_edges | (short < .60) | (glyph < .35) | (previous & ((short <= .78) | (glyph <= .45)))
        badges = _layout_badges(cards, plane, centers, small, previous_layout)
        return cls(cards, plane, eye, np.linalg.norm(centers, axis=1), short, glyph, small, badges, _unit(vectors))

    def hit(self, uv, stable=None):
        """Return (exact/expanded priority, area/angle, tie break, index) for this ray."""
        quads = self.cards.quads
        ends = np.roll(quads, -1, axis=1)
        edges = ends - quads
        delta = uv - quads
        cross = edges[..., 0] * delta[..., 1] - edges[..., 1] * delta[..., 0]
        boundary = (abs(cross) <= 1e-12) & ((delta * (uv - ends)).sum(axis=-1) <= 0)
        crosses_y = (quads[..., 1] > uv[1]) != (ends[..., 1] > uv[1])
        crossings = crosses_y & ((cross > 0) == (edges[..., 1] > 0))
        exact = (boundary.any(axis=1) | np.logical_xor.reduce(crossings, axis=1)) & (self.cards.areas > 0)
        indices = np.flatnonzero(exact)
        if len(indices):
            i = min(indices, key=lambda i: (self.cards.areas[i], i))
            return 0, self.cards.areas[i], False, int(i)
        if not np.any(self.small):
            return None
        ray = _unit(self.plane.local_to_world(uv) - self.eye)
        # Closest point on each great-circle arc, clamped to its endpoints.
        a, b = self.rays, np.roll(self.rays, -1, axis=1)
        normals = _unit(np.cross(a, b))
        projected = _unit(ray - (normals @ ray)[..., None] * normals)
        interior = ((np.cross(a, projected) * normals).sum(axis=-1) >= 0) & (
            (np.cross(projected, b) * normals).sum(axis=-1) >= 0)
        distances = np.minimum(_angle(ray, a), np.where(interior, _angle(ray, projected), np.inf)).min(axis=1)
        eligible = self.small & (distances <= .30)
        centers = self.plane.local_to_world(self.layout.centers_uv)
        in_badge = _angle(ray, centers - self.eye) <= .65
        eligible[self.small] |= in_badge[self.layout.owners[self.small]]
        return min(((1, round(float(distances[i]), 9), i != stable, int(i))
                    for i in np.flatnonzero(eligible)), default=None)


_BADGE_OFFSETS = np.array(((0, 0), (0, -2), (2, 0), (0, 2), (-2, 0),
                           (0, -3), (3, 0), (0, 3), (-3, 0)))


def _layout_badges(cards, plane, vectors, small, previous):
    size = np.asarray(cards.texture_size)
    indices = np.flatnonzero(small)
    centers = cards.centers[indices] * size
    axes = plane.transform[:3, :2].T * (np.array((plane.width, -plane.height)) / size)[:, None]
    rays = vectors[indices, None, :]
    per_pixel = np.maximum(_angle(rays - axes / 2, rays + axes / 2), 1e-6)
    radii = np.clip(2 * np.rint(.325 / per_pixel / 2), 2, (size - 1) // 2).astype(int)
    points = np.rint(centers[:, None, :]).astype(int) + _BADGE_OFFSETS * radii[:, None, :]
    points = np.clip(points, radii[:, None, :], size - 1 - radii[:, None, :])
    moved = (points[:, 1:] - centers[:, None, :]) @ axes
    points[:, 1:][_angle(rays, rays + moved) > 1.2] = -1
    slots = np.column_stack((indices, radii, points.reshape(len(indices), _BADGE_OFFSETS.size)))
    if previous is not None and len(previous.owners) == len(small) and np.array_equal(slots, previous.slots):
        return previous

    placed, grid = [], {}
    owners = np.full(len(small), -1, dtype=int)
    cell = max(8, int(np.median(radii) * 2)) if len(indices) else 8
    for index, (rx, ry), candidates in zip(indices.tolist(), radii.tolist(), points.tolist()):
        for trial, (x, y) in enumerate(candidates):
            if x < 0:
                continue
            cells = [(cx, cy) for cx in range((x-rx)//cell, (x+rx)//cell+1)
                     for cy in range((y-ry)//cell, (y+ry)//cell+1)]
            neighbors = {j for c in cells for j in grid.get(c, ())}
            collisions = []
            for j in neighbors:
                bx, by, brx, bry, _ = placed[j]
                gap = ((x-bx) / (rx+brx))**2 + ((y-by) / (ry+bry))**2
                if gap < 1:
                    collisions.append((gap, j))
            if collisions:
                if trial == 0:
                    merge_into = min(collisions)[1]
                continue
            owners[index] = len(placed)
            for c in cells:
                grid.setdefault(c, []).append(len(placed))
            placed.append((x, y, rx, ry, [index]))
            break
        else:
            placed[merge_into][4].append(index)
            owners[index] = merge_into
    badges = tuple(Badge(x, y, rx, ry, tuple(members)) for x, y, rx, ry, members in placed)
    centers_uv = np.asarray([p[:2] for p in placed]).reshape(-1, 2) / size
    return BadgeLayout(slots, badges, centers_uv, owners)


def reading_order(blocks, boxed_count=None):
    """Read spanning rows between bands of columns. Synthetic cloud boxes keep response order."""
    count = len(blocks) if boxed_count is None else boxed_count
    bounds = [(i, *np.min(q, axis=0), *np.max(q, axis=0)) for i, (q, _, _) in enumerate(blocks[:count])]
    rows = []
    for item in sorted(bounds, key=lambda b: (b[2], b[1], b[0])):
        _, _, top, _, bottom = item
        for row in reversed(rows):
            # Use the first box as the row reference to avoid chains bridging several lines.
            ref = row[0]
            if min(bottom, ref[4]) - max(top, ref[2]) >= .5 * min(bottom - top, ref[4] - ref[2]):
                row.append(item)
                break
        else:
            rows.append([item])
    # Infer a recurring gutter from box extents, including staggered column starts.
    edges = sorted({x for b in bounds for x in (b[1], b[3])})
    best, gutter = None, None
    for lo, hi in zip(edges, edges[1:]):
        mid = (lo + hi) / 2
        left = [b for b in bounds if b[3] <= mid]
        right = [b for b in bounds if b[1] >= mid]
        if not left or not right or max(len(left), len(right)) < 2:
            continue
        if min(max(b[4] for b in group) for group in (left, right)) <= max(
                min(b[2] for b in group) for group in (left, right)):
            continue
        score = (len(left) + len(right), min(len(left), len(right)), hi - lo)
        if best is None or score > best:
            best, gutter = score, mid
    order, deferred = [], []
    for row in rows:
        row.sort(key=lambda b: (b[1], b[2], b[0]))
        if gutter is None or any(b[1] < gutter < b[3] for b in row):
            order.extend(deferred)
            deferred.clear()
            order.extend(b[0] for b in row)
        else:
            order.extend(b[0] for b in row if b[3] <= gutter)
            deferred.extend(b[0] for b in row if b[1] >= gutter)
    return tuple(order + deferred + list(range(count, len(blocks))))
