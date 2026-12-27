//! Exact-predicate planar geometry primitives and spatial indexes.

use rayon::prelude::*;
use robust::{orient2d as robust_orient2d, Coord};
use rstar::{RTree, RTreeObject, AABB};

/// A two-dimensional point in projected (metric) or geographic coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

impl Point {
    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn distance_sq(self, other: Self) -> f64 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        dx * dx + dy * dy
    }

    #[inline]
    pub fn distance(self, other: Self) -> f64 {
        self.distance_sq(other).sqrt()
    }

    #[inline]
    pub fn midpoint(self, other: Self) -> Self {
        Self::new(0.5 * (self.x + other.x), 0.5 * (self.y + other.y))
    }

    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn sub(self, other: Self) -> Self {
        Self::new(self.x - other.x, self.y - other.y)
    }

    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn add(self, other: Self) -> Self {
        Self::new(self.x + other.x, self.y + other.y)
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s)
    }

    #[inline]
    pub fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y
    }

    #[inline]
    pub fn cross(self, other: Self) -> f64 {
        self.x * other.y - self.y * other.x
    }
}

impl From<[f64; 2]> for Point {
    fn from(v: [f64; 2]) -> Self {
        Self::new(v[0], v[1])
    }
}

impl From<Point> for [f64; 2] {
    fn from(p: Point) -> Self {
        [p.x, p.y]
    }
}

/// Axis-aligned bounding box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BBox {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
}

impl BBox {
    pub fn new(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Self {
        Self {
            min_x: min_x.min(max_x),
            min_y: min_y.min(max_y),
            max_x: max_x.max(min_x),
            max_y: max_y.max(min_y),
        }
    }

    pub fn from_points(points: &[Point]) -> Option<Self> {
        let first = *points.first()?;
        let mut b = Self::new(first.x, first.y, first.x, first.y);
        for p in &points[1..] {
            b.expand_point(*p);
        }
        Some(b)
    }

    pub fn expand_point(&mut self, p: Point) {
        self.min_x = self.min_x.min(p.x);
        self.min_y = self.min_y.min(p.y);
        self.max_x = self.max_x.max(p.x);
        self.max_y = self.max_y.max(p.y);
    }

    pub fn union(self, other: Self) -> Self {
        Self {
            min_x: self.min_x.min(other.min_x),
            min_y: self.min_y.min(other.min_y),
            max_x: self.max_x.max(other.max_x),
            max_y: self.max_y.max(other.max_y),
        }
    }

    pub fn intersects(&self, other: &Self) -> bool {
        self.min_x <= other.max_x
            && self.max_x >= other.min_x
            && self.min_y <= other.max_y
            && self.max_y >= other.min_y
    }

    pub fn contains_point(&self, p: Point) -> bool {
        p.x >= self.min_x && p.x <= self.max_x && p.y >= self.min_y && p.y <= self.max_y
    }

    pub fn contains_bbox(&self, other: &Self) -> bool {
        other.min_x >= self.min_x
            && other.max_x <= self.max_x
            && other.min_y >= self.min_y
            && other.max_y <= self.max_y
    }

    pub fn center(&self) -> Point {
        Point::new(
            0.5 * (self.min_x + self.max_x),
            0.5 * (self.min_y + self.max_y),
        )
    }

    pub fn width(&self) -> f64 {
        self.max_x - self.min_x
    }

    pub fn height(&self) -> f64 {
        self.max_y - self.min_y
    }

    pub fn area(&self) -> f64 {
        self.width() * self.height()
    }

    pub fn as_aabb(&self) -> AABB<[f64; 2]> {
        AABB::from_corners([self.min_x, self.min_y], [self.max_x, self.max_y])
    }
}

/// Adaptive-precision orientation test. Positive when `a -> b -> c` turns left.
#[inline]
pub fn orient2d(a: Point, b: Point, c: Point) -> f64 {
    robust_orient2d(
        Coord { x: a.x, y: a.y },
        Coord { x: b.x, y: b.y },
        Coord { x: c.x, y: c.y },
    )
}

/// Signed area of triangle `(a, b, c)`; positive for counter-clockwise triangles.
#[inline]
pub fn signed_area(a: Point, b: Point, c: Point) -> f64 {
    0.5 * orient2d(a, b, c)
}

#[inline]
pub fn triangle_area(a: Point, b: Point, c: Point) -> f64 {
    signed_area(a, b, c).abs()
}

/// Interior angles of a triangle in degrees, in vertex order.
pub fn triangle_angles_deg(a: Point, b: Point, c: Point) -> [f64; 3] {
    let ab = b.sub(a);
    let ac = c.sub(a);
    let ba = a.sub(b);
    let bc = c.sub(b);
    let ca = a.sub(c);
    let cb = b.sub(c);

    let angle = |u: Point, v: Point| -> f64 {
        let denom = (u.dot(u) * v.dot(v)).sqrt();
        if denom <= f64::MIN_POSITIVE {
            return 0.0;
        }
        (u.dot(v) / denom).clamp(-1.0, 1.0).acos().to_degrees()
    };
    [angle(ab, ac), angle(ba, bc), angle(ca, cb)]
}

/// Minimum interior angle of a triangle in degrees.
pub fn min_angle_deg(a: Point, b: Point, c: Point) -> f64 {
    triangle_angles_deg(a, b, c)
        .into_iter()
        .fold(f64::INFINITY, f64::min)
}

/// Normalized triangle quality in `[0, 1]`; 1 for an equilateral triangle.
pub fn triangle_quality(a: Point, b: Point, c: Point) -> f64 {
    let area = triangle_area(a, b, c);
    let l1 = a.distance_sq(b);
    let l2 = b.distance_sq(c);
    let l3 = c.distance_sq(a);
    let denom = l1 + l2 + l3;
    if denom <= f64::MIN_POSITIVE {
        return 0.0;
    }
    (4.0 * 3.0_f64.sqrt() * area / denom).clamp(0.0, 1.0)
}

/// Aspect ratio of a triangle (longest edge divided by twice the inradius, >= 1).
/// Circumcenter of a triangle (returns `None` for degenerate collinear input).
pub fn triangle_circumcenter(a: Point, b: Point, c: Point) -> Option<Point> {
    let bx = b.x - a.x;
    let by = b.y - a.y;
    let cx = c.x - a.x;
    let cy = c.y - a.y;
    let d = 2.0 * (bx * cy - by * cx);
    if d.abs() <= 1e-30 {
        return None;
    }
    let b2 = bx * bx + by * by;
    let c2 = cx * cx + cy * cy;
    let ux = (cy * b2 - by * c2) / d;
    let uy = (bx * c2 - cx * b2) / d;
    Some(Point::new(a.x + ux, a.y + uy))
}

pub fn triangle_aspect_ratio(a: Point, b: Point, c: Point) -> f64 {
    let area = triangle_area(a, b, c);
    if area <= f64::MIN_POSITIVE {
        return f64::INFINITY;
    }
    let longest = a
        .distance_sq(b)
        .max(b.distance_sq(c))
        .max(c.distance_sq(a))
        .sqrt();
    let s = 0.5 * (a.distance(b) + b.distance(c) + c.distance(a));
    let inradius = area / s;
    longest / (2.0 * inradius)
}

/// Distance from `p` to the closest point on segment `[a, b]`.
pub fn point_segment_distance(p: Point, a: Point, b: Point) -> f64 {
    closest_point_on_segment(p, a, b).distance(p)
}

/// Closest point on segment `[a, b]` to `p`.
pub fn closest_point_on_segment(p: Point, a: Point, b: Point) -> Point {
    let ab = b.sub(a);
    let len_sq = ab.dot(ab);
    if len_sq <= f64::MIN_POSITIVE {
        return a;
    }
    let t = (p.sub(a).dot(ab) / len_sq).clamp(0.0, 1.0);
    a.add(ab.scale(t))
}

/// True if `p` lies exactly on segment `[a, b]` under exact orientation predicates.
#[inline]
pub fn point_on_segment(p: Point, a: Point, b: Point) -> bool {
    orient2d(a, b, p) == 0.0
        && p.x >= a.x.min(b.x)
        && p.x <= a.x.max(b.x)
        && p.y >= a.y.min(b.y)
        && p.y <= a.y.max(b.y)
}

/// Exact closed-segment intersection test (touching and collinear overlap count).
pub fn segments_intersect(a: Point, b: Point, c: Point, d: Point) -> bool {
    let o1 = orient2d(a, b, c);
    let o2 = orient2d(a, b, d);
    let o3 = orient2d(c, d, a);
    let o4 = orient2d(c, d, b);
    if ((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0))
        && ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0))
    {
        return true;
    }
    (o1 == 0.0 && point_on_segment(c, a, b))
        || (o2 == 0.0 && point_on_segment(d, a, b))
        || (o3 == 0.0 && point_on_segment(a, c, d))
        || (o4 == 0.0 && point_on_segment(b, c, d))
}

/// Location of a point relative to a ring or polygon.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointLocation {
    Outside,
    Inside,
    Boundary,
}

impl PointLocation {
    pub fn is_inside_or_boundary(self) -> bool {
        !matches!(self, PointLocation::Outside)
    }
}

/// Winding-number point-in-ring test with exact orientation predicates.
/// The ring is closed implicitly; the closing duplicate is optional.
pub fn point_in_ring(p: Point, ring: &[Point]) -> PointLocation {
    let n = ring.len();
    if n < 3 {
        return PointLocation::Outside;
    }
    let mut winding = 0i32;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        if point_on_segment(p, a, b) {
            return PointLocation::Boundary;
        }
        if a.y <= p.y {
            if b.y > p.y && orient2d(a, b, p) > 0.0 {
                winding += 1;
            }
        } else if b.y <= p.y && orient2d(a, b, p) < 0.0 {
            winding -= 1;
        }
    }
    if winding == 0 {
        PointLocation::Outside
    } else {
        PointLocation::Inside
    }
}

/// Signed area of a ring using the shoelace formula (positive for CCW).
pub fn ring_signed_area(ring: &[Point]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        sum += a.x * b.y - b.x * a.y;
    }
    0.5 * sum
}

pub fn ring_area(ring: &[Point]) -> f64 {
    ring_signed_area(ring).abs()
}

pub fn ring_centroid(ring: &[Point]) -> Option<Point> {
    let n = ring.len();
    if n == 0 {
        return None;
    }
    let a2 = 2.0 * ring_signed_area(ring);
    if a2.abs() <= f64::MIN_POSITIVE {
        let sx: f64 = ring.iter().map(|p| p.x).sum();
        let sy: f64 = ring.iter().map(|p| p.y).sum();
        return Some(Point::new(sx / n as f64, sy / n as f64));
    }
    let mut cx = 0.0;
    let mut cy = 0.0;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        let cross = a.x * b.y - b.x * a.y;
        cx += (a.x + b.x) * cross;
        cy += (a.y + b.y) * cross;
    }
    Some(Point::new(cx / (3.0 * a2), cy / (3.0 * a2)))
}

/// Remove consecutive duplicate vertices and an explicit closing duplicate.
pub fn clean_ring(ring: &[Point]) -> Vec<Point> {
    let mut out: Vec<Point> = Vec::with_capacity(ring.len());
    for &p in ring {
        if out.last().is_none_or(|q| q.distance_sq(p) > 0.0) {
            out.push(p);
        }
    }
    if out.len() > 1 && out.first().unwrap().distance_sq(*out.last().unwrap()) <= 0.0 {
        out.pop();
    }
    out
}

/// Return an open ring with counter-clockwise orientation.
pub fn normalize_ring_ccw(ring: &[Point]) -> Vec<Point> {
    let mut out = clean_ring(ring);
    if ring_signed_area(&out) < 0.0 {
        out.reverse();
    }
    out
}

/// Return an open ring with clockwise orientation (used for holes).
pub fn normalize_ring_cw(ring: &[Point]) -> Vec<Point> {
    let mut out = clean_ring(ring);
    if ring_signed_area(&out) > 0.0 {
        out.reverse();
    }
    out
}

/// A polygon with an exterior ring and zero or more interior hole rings.
#[derive(Clone, Debug)]
pub struct Polygon {
    pub exterior: Vec<Point>,
    pub holes: Vec<Vec<Point>>,
}

impl Polygon {
    pub fn new(exterior: Vec<Point>, holes: Vec<Vec<Point>>) -> Self {
        Self {
            exterior: clean_ring(&exterior),
            holes: holes
                .into_iter()
                .map(|h| clean_ring(&h))
                .filter(|h| h.len() >= 3)
                .collect(),
        }
    }

    pub fn bbox(&self) -> Option<BBox> {
        BBox::from_points(&self.exterior)
    }

    pub fn area(&self) -> f64 {
        let mut area = ring_area(&self.exterior);
        for hole in &self.holes {
            area -= ring_area(hole);
        }
        area.max(0.0)
    }

    pub fn locate(&self, p: Point) -> PointLocation {
        match point_in_ring(p, &self.exterior) {
            PointLocation::Outside => PointLocation::Outside,
            PointLocation::Boundary => PointLocation::Boundary,
            PointLocation::Inside => {
                let mut boundary = false;
                for hole in &self.holes {
                    match point_in_ring(p, hole) {
                        PointLocation::Inside => return PointLocation::Outside,
                        PointLocation::Boundary => boundary = true,
                        PointLocation::Outside => {}
                    }
                }
                if boundary {
                    PointLocation::Boundary
                } else {
                    PointLocation::Inside
                }
            }
        }
    }

    pub fn contains_inclusive(&self, p: Point) -> bool {
        self.locate(p).is_inside_or_boundary()
    }

    pub fn contains_strict(&self, p: Point) -> bool {
        self.locate(p) == PointLocation::Inside
    }

    /// All rings (exterior first, then holes).
    pub fn rings(&self) -> Vec<&[Point]> {
        let mut rings = Vec::with_capacity(1 + self.holes.len());
        rings.push(self.exterior.as_slice());
        for hole in &self.holes {
            rings.push(hole.as_slice());
        }
        rings
    }

    /// Distance to the polygon boundary (positive everywhere).
    pub fn distance_to_boundary(&self, p: Point) -> f64 {
        self.rings()
            .into_iter()
            .flat_map(ring_segments)
            .map(|(a, b)| point_segment_distance(p, a, b))
            .fold(f64::INFINITY, f64::min)
    }
}

/// An unordered collection of polygons (supports multi-island archipelagos).
#[derive(Clone, Debug, Default)]
pub struct MultiPolygon {
    pub polygons: Vec<Polygon>,
}

impl MultiPolygon {
    pub fn new(polygons: Vec<Polygon>) -> Self {
        Self { polygons }
    }

    pub fn is_empty(&self) -> bool {
        self.polygons.is_empty()
    }

    pub fn bbox(&self) -> Option<BBox> {
        let mut out: Option<BBox> = None;
        for poly in &self.polygons {
            if let Some(b) = poly.bbox() {
                out = Some(match out {
                    Some(existing) => existing.union(b),
                    None => b,
                });
            }
        }
        out
    }

    pub fn area(&self) -> f64 {
        self.polygons.iter().map(Polygon::area).sum()
    }

    pub fn contains_inclusive(&self, p: Point) -> bool {
        self.polygons.iter().any(|poly| poly.contains_inclusive(p))
    }

    pub fn contains_strict(&self, p: Point) -> bool {
        self.polygons.iter().any(|poly| poly.contains_strict(p))
    }

    /// Signed distance to the closest ring: negative inside water, positive outside.
    pub fn signed_distance(&self, p: Point) -> f64 {
        let mut best = f64::INFINITY;
        for poly in &self.polygons {
            for ring in poly.rings() {
                for (a, b) in ring_segments(ring) {
                    let d = point_segment_distance(p, a, b);
                    if d < best {
                        best = d;
                    }
                }
            }
        }
        if best.is_infinite() {
            return f64::INFINITY;
        }
        if self.contains_inclusive(p) {
            -best
        } else {
            best
        }
    }

    /// Average edge length of all rings (used for tolerances).
    pub fn mean_edge_length(&self) -> Option<f64> {
        let mut total = 0.0;
        let mut count = 0usize;
        for poly in &self.polygons {
            for ring in poly.rings() {
                for (a, b) in ring_segments(ring) {
                    total += a.distance(b);
                    count += 1;
                }
            }
        }
        if count == 0 {
            None
        } else {
            Some(total / count as f64)
        }
    }
}

pub fn ring_segments(ring: &[Point]) -> impl Iterator<Item = (Point, Point)> + '_ {
    let n = ring.len();
    (0..n).map(move |i| (ring[i], ring[(i + 1) % n]))
}

/// A single line segment used for spatial distance queries.
#[derive(Clone, Debug)]
pub struct Segment {
    pub a: Point,
    pub b: Point,
}

impl Segment {
    pub fn new(a: Point, b: Point) -> Self {
        Self { a, b }
    }

    pub fn distance(&self, p: Point) -> f64 {
        point_segment_distance(p, self.a, self.b)
    }

    pub fn bbox(&self) -> BBox {
        BBox::new(
            self.a.x.min(self.b.x),
            self.a.y.min(self.b.y),
            self.a.x.max(self.b.x),
            self.a.y.max(self.b.y),
        )
    }
}

/// Spatial R*-tree index over a polygon collection, with a y-binned
/// point-location accelerator for fast repeated point-in-polygon queries.
#[derive(Clone, Debug)]
pub struct DomainIndex {
    domain: MultiPolygon,
    polygon_tree: RTree<PolygonItem>,
    segment_tree: RTree<SegmentItem>,
    locator: Option<Locator>,
}

#[derive(Clone, Debug)]
struct LocatorSegment {
    a: Point,
    b: Point,
    polygon: u32,
    ring: u32,
}

#[derive(Clone, Debug)]
struct Locator {
    y_min: f64,
    inv_bin_h: f64,
    n_bins: usize,
    bins: Vec<Vec<u32>>,
    segments: Vec<LocatorSegment>,
    ring_counts: Vec<usize>,
}

const BIT_LIMIT: usize = 512;

impl Locator {
    fn build(domain: &MultiPolygon) -> Option<Self> {
        let bbox = domain.bbox()?;
        let mut segments: Vec<LocatorSegment> = Vec::new();
        let mut ring_counts: Vec<usize> = Vec::with_capacity(domain.polygons.len());
        for (poly_idx, poly) in domain.polygons.iter().enumerate() {
            let rings = poly.rings();
            ring_counts.push(rings.len().max(1));
            for (ring_idx, ring) in rings.into_iter().enumerate() {
                for (a, b) in ring_segments(ring) {
                    if a.distance_sq(b) > 0.0 {
                        segments.push(LocatorSegment {
                            a,
                            b,
                            polygon: poly_idx as u32,
                            ring: ring_idx as u32,
                        });
                    }
                }
            }
        }
        if segments.is_empty() {
            return None;
        }
        let height = bbox.height();
        let n_bins = ((segments.len() as f64).sqrt() * 2.0)
            .round()
            .clamp(8.0, 512.0) as usize;
        let bin_h = if height > 0.0 {
            height / n_bins as f64
        } else {
            1.0
        };
        let inv_bin_h = 1.0 / bin_h;
        let mut bins: Vec<Vec<u32>> = vec![Vec::new(); n_bins];
        for (idx, seg) in segments.iter().enumerate() {
            let y_lo = seg.a.y.min(seg.b.y);
            let y_hi = seg.a.y.max(seg.b.y);
            let first = (((y_lo - bbox.min_y) * inv_bin_h).floor() as isize)
                .clamp(0, n_bins as isize - 1) as usize;
            let last = (((y_hi - bbox.min_y) * inv_bin_h).floor() as isize)
                .clamp(0, n_bins as isize - 1) as usize;
            for bin in bins.iter_mut().take(last + 1).skip(first) {
                bin.push(idx as u32);
            }
        }
        Some(Self {
            y_min: bbox.min_y,
            inv_bin_h,
            n_bins,
            bins,
            segments,
            ring_counts,
        })
    }

    #[inline]
    fn locate_in_polygon(&self, poly_idx: usize, p: Point) -> PointLocation {
        let Some(bin) = self.bin_for(p.y) else {
            return PointLocation::Outside;
        };
        let ring_count = self.ring_counts.get(poly_idx).copied().unwrap_or(0);
        if ring_count == 0 {
            return PointLocation::Outside;
        }
        if ring_count <= BIT_LIMIT {
            let mut bits = [0u64; BIT_LIMIT / 64];
            for &seg_idx in &self.bins[bin] {
                let seg = &self.segments[seg_idx as usize];
                if seg.polygon as usize != poly_idx {
                    continue;
                }
                let o = orient2d(seg.a, seg.b, p);
                if o == 0.0 && point_on_segment(p, seg.a, seg.b) {
                    return PointLocation::Boundary;
                }
                let crosses = (seg.a.y <= p.y && seg.b.y > p.y && o > 0.0)
                    || (seg.a.y > p.y && seg.b.y <= p.y && o < 0.0);
                if crosses {
                    let ring = seg.ring as usize;
                    bits[ring / 64] ^= 1u64 << (ring % 64);
                }
            }
            let inside_ring = |ring: usize| -> bool { (bits[ring / 64] >> (ring % 64)) & 1 == 1 };
            if !inside_ring(0) {
                return PointLocation::Outside;
            }
            for local in 1..ring_count {
                if inside_ring(local) {
                    return PointLocation::Outside;
                }
            }
            PointLocation::Inside
        } else {
            let mut parity = vec![false; ring_count];
            for &seg_idx in &self.bins[bin] {
                let seg = &self.segments[seg_idx as usize];
                if seg.polygon as usize != poly_idx {
                    continue;
                }
                let o = orient2d(seg.a, seg.b, p);
                if o == 0.0 && point_on_segment(p, seg.a, seg.b) {
                    return PointLocation::Boundary;
                }
                let crosses = (seg.a.y <= p.y && seg.b.y > p.y && o > 0.0)
                    || (seg.a.y > p.y && seg.b.y <= p.y && o < 0.0);
                if crosses {
                    parity[seg.ring as usize] = !parity[seg.ring as usize];
                }
            }
            if !parity[0] || parity[1..].iter().any(|&inside| inside) {
                PointLocation::Outside
            } else {
                PointLocation::Inside
            }
        }
    }

    #[inline]
    fn bin_for(&self, y: f64) -> Option<usize> {
        let scaled = (y - self.y_min) * self.inv_bin_h;
        if !scaled.is_finite() {
            return None;
        }
        let idx = scaled.floor() as isize;
        if idx < 0 || idx >= self.n_bins as isize {
            None
        } else {
            Some(idx as usize)
        }
    }
}

#[derive(Clone, Debug)]
struct PolygonItem {
    index: usize,
    envelope: AABB<[f64; 2]>,
}

impl RTreeObject for PolygonItem {
    type Envelope = AABB<[f64; 2]>;

    fn envelope(&self) -> Self::Envelope {
        self.envelope
    }
}

#[derive(Clone, Debug)]
struct SegmentItem {
    segment: Segment,
    envelope: AABB<[f64; 2]>,
}

impl RTreeObject for SegmentItem {
    type Envelope = AABB<[f64; 2]>;

    fn envelope(&self) -> Self::Envelope {
        self.envelope
    }
}

impl rstar::PointDistance for SegmentItem {
    fn distance_2(&self, point: &[f64; 2]) -> f64 {
        let d = self.segment.distance(Point::new(point[0], point[1]));
        d * d
    }
}

impl DomainIndex {
    pub fn new(domain: MultiPolygon) -> Self {
        let mut polygon_items = Vec::with_capacity(domain.polygons.len());
        let mut segment_items = Vec::new();
        for (idx, poly) in domain.polygons.iter().enumerate() {
            if let Some(bbox) = poly.bbox() {
                polygon_items.push(PolygonItem {
                    index: idx,
                    envelope: bbox.as_aabb(),
                });
            }
            for ring in poly.rings() {
                for (a, b) in ring_segments(ring) {
                    segment_items.push(SegmentItem {
                        segment: Segment::new(a, b),
                        envelope: Segment::new(a, b).bbox().as_aabb(),
                    });
                }
            }
        }
        let locator = Locator::build(&domain);
        Self {
            domain,
            polygon_tree: RTree::bulk_load(polygon_items),
            segment_tree: RTree::bulk_load(segment_items),
            locator,
        }
    }

    pub fn domain(&self) -> &MultiPolygon {
        &self.domain
    }

    #[inline]
    pub fn locate(&self, p: Point) -> PointLocation {
        let probe = AABB::from_point([p.x, p.y]);
        for item in self.polygon_tree.locate_in_envelope_intersecting(&probe) {
            let location = match &self.locator {
                Some(locator) => locator.locate_in_polygon(item.index, p),
                None => self.domain.polygons[item.index].locate(p),
            };
            if location != PointLocation::Outside {
                return location;
            }
        }
        PointLocation::Outside
    }

    #[inline]
    pub fn contains_inclusive(&self, p: Point) -> bool {
        self.locate(p) != PointLocation::Outside
    }

    /// Negative inside the domain, positive outside; magnitude is distance to the boundary.
    #[inline]
    pub fn signed_distance(&self, p: Point) -> f64 {
        let nearest = self.segment_tree.nearest_neighbor(&[p.x, p.y]);
        let Some(item) = nearest else {
            return f64::INFINITY;
        };
        let d = item.segment.distance(p);
        if self.contains_inclusive(p) {
            -d
        } else {
            d
        }
    }

    /// Nearest boundary distance, always non-negative.
    #[inline]
    pub fn boundary_distance(&self, p: Point) -> f64 {
        self.segment_tree
            .nearest_neighbor(&[p.x, p.y])
            .map_or(f64::INFINITY, |item| item.segment.distance(p))
    }

    pub fn nearest_segment(&self, p: Point) -> Option<(Point, Point, f64)> {
        let item = self.segment_tree.nearest_neighbor(&[p.x, p.y])?;
        Some((item.segment.a, item.segment.b, item.segment.distance(p)))
    }
}

/// Vectorized point-in-polygon test, optionally parallelized with rayon.
pub fn inpoly(points: &[Point], domain: &MultiPolygon, parallel: bool) -> Vec<bool> {
    let index = DomainIndex::new(domain.clone());
    if parallel && points.len() >= 2048 {
        points
            .par_iter()
            .map(|&p| index.contains_inclusive(p))
            .collect()
    } else {
        points
            .iter()
            .map(|&p| index.contains_inclusive(p))
            .collect()
    }
}

/// Vectorized signed-distance query, optionally parallelized with rayon.
pub fn dpoly(points: &[Point], domain: &MultiPolygon, parallel: bool) -> Vec<f64> {
    let index = DomainIndex::new(domain.clone());
    dpoly_indexed(points, &index, parallel)
}

/// Signed-distance query against a prebuilt spatial index.
pub fn dpoly_indexed(points: &[Point], index: &DomainIndex, parallel: bool) -> Vec<f64> {
    if parallel && points.len() >= 2048 {
        points
            .par_iter()
            .map(|&p| index.signed_distance(p))
            .collect()
    } else {
        points.iter().map(|&p| index.signed_distance(p)).collect()
    }
}

/// Point-in-polygon query against a prebuilt spatial index.
pub fn inpoly_indexed(points: &[Point], index: &DomainIndex, parallel: bool) -> Vec<bool> {
    if parallel && points.len() >= 2048 {
        points
            .par_iter()
            .map(|&p| index.contains_inclusive(p))
            .collect()
    } else {
        points
            .iter()
            .map(|&p| index.contains_inclusive(p))
            .collect()
    }
}

/// Validate basic ring integrity and return a human-readable error if invalid.
pub fn validate_polygon(poly: &Polygon) -> Result<(), String> {
    if poly.exterior.len() < 3 {
        return Err("polygon exterior ring has fewer than 3 distinct points".into());
    }
    if ring_area(&poly.exterior) <= f64::MIN_POSITIVE {
        return Err("polygon exterior ring has zero area".into());
    }
    for (i, hole) in poly.holes.iter().enumerate() {
        if hole.len() < 3 {
            return Err(format!("hole {i} has fewer than 3 distinct points"));
        }
        if ring_area(hole) <= f64::MIN_POSITIVE {
            return Err(format!("hole {i} has zero area"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(x0: f64, y0: f64, s: f64) -> Vec<Point> {
        vec![
            Point::new(x0, y0),
            Point::new(x0 + s, y0),
            Point::new(x0 + s, y0 + s),
            Point::new(x0, y0 + s),
        ]
    }

    #[test]
    fn orientation_is_exact_for_collinear_points() {
        let a = Point::new(0.5, 0.5);
        let b = Point::new(1.5, 1.5);
        let c = Point::new(2.5, 2.5);
        assert_eq!(orient2d(a, b, c), 0.0);
        assert!(
            orient2d(
                Point::new(0.0, 0.0),
                Point::new(1.0, 0.0),
                Point::new(0.0, 1.0)
            ) > 0.0
        );
    }

    #[test]
    fn polygon_with_hole_handles_boundaries() {
        let poly = Polygon::new(square(0.0, 0.0, 10.0), vec![square(3.0, 3.0, 4.0)]);
        assert!(poly.contains_strict(Point::new(1.0, 1.0)));
        assert!(!poly.contains_inclusive(Point::new(4.0, 4.0)));
        assert!(poly.contains_inclusive(Point::new(3.0, 4.0)));
        assert!(poly.contains_inclusive(Point::new(0.0, 5.0)));
        assert!(poly.area() == 100.0 - 16.0);
    }

    #[test]
    fn signed_distance_is_negative_inside() {
        let mp = MultiPolygon::new(vec![Polygon::new(square(0.0, 0.0, 10.0), vec![])]);
        assert!((mp.signed_distance(Point::new(2.0, 5.0)) + 2.0).abs() < 1e-12);
        assert!((mp.signed_distance(Point::new(-3.0, 5.0)) - 3.0).abs() < 1e-12);
        assert_eq!(mp.signed_distance(Point::new(0.0, 5.0)), 0.0);
    }

    #[test]
    fn tree_indexed_queries_match_bruteforce() {
        let mp = MultiPolygon::new(vec![
            Polygon::new(square(0.0, 0.0, 10.0), vec![square(4.0, 4.0, 2.0)]),
            Polygon::new(square(20.0, 0.0, 5.0), vec![]),
        ]);
        let index = DomainIndex::new(mp.clone());
        let pts = [
            Point::new(2.0, 2.0),
            Point::new(4.5, 4.5),
            Point::new(22.0, 2.0),
            Point::new(12.0, 2.0),
        ];
        for p in pts {
            assert_eq!(index.contains_inclusive(p), mp.contains_inclusive(p));
            assert!((index.signed_distance(p) - mp.signed_distance(p)).abs() < 1e-12);
        }
        assert_eq!(inpoly(&pts, &mp, false), vec![true, false, true, false]);
    }
}
