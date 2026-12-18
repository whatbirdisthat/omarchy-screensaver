//! The world's compass, the cove the ship lies in, and the ship's slow round inside it.
//!
//! World x runs east and z north, in metres; an azimuth is radians clockwise from north, so a
//! direction at azimuth `a` is `(sin a, cos a)`. The cove is centred on the origin. Land wraps
//! it from a north-west headland clockwise through tall cliffs to the north, cliffs again to
//! the east-north-east and sandy beaches to the east, to a low south-east headland; the sea
//! is open from the south-east round through the south to the north-west. The ship rounds a
//! wide ellipse in the cove at about two knots, always well off the shore, and the eye rests
//! towards the land.

use std::f64::consts::{PI, TAU};

/// Degrees to radians.
const fn deg(d: f64) -> f64 {
    d * PI / 180.0
}

/// The world azimuth from one point to another, in (-π, π].
pub fn azimuth(dx: f64, dz: f64) -> f64 {
    dx.atan2(dz)
}

/// Where the land arc starts (the north-west headland) and how far clockwise it runs (to the
/// south-east headland).
pub const LAND_FROM: f64 = deg(300.0);
pub const LAND_SPAN: f64 = deg(190.0);
/// Past either end of the arc the land tapers away: inland distance falls by this share of
/// the range per radian outside the arc, so each headland is a wedge narrowing out to sea.
const HEADLAND_TAPER: f64 = 6.0;

/// The coast round the cove, by compass bearing from its centre: the shore's distance (m),
/// the cliffs' height (m), how much of the shore is cliff (0 a beach, 1 sheer), and how high
/// the land behind rises, as a share of the tallest mountains. Bearings run clockwise from
/// the north-west headland; between entries, values ease from one to the next.
const COAST: [(f64, [f64; 4]); 10] = [
    (300.0, [1450.0, 45.0, 1.0, 0.35]),
    (330.0, [1490.0, 90.0, 1.0, 0.7]),
    (355.0, [1570.0, 140.0, 1.0, 1.0]),
    (20.0, [1530.0, 130.0, 1.0, 1.0]),
    (60.0, [1320.0, 85.0, 1.0, 0.6]),
    (72.0, [1290.0, 60.0, 0.9, 0.45]),
    (80.0, [1260.0, 0.0, 0.0, 0.3]),
    (95.0, [1230.0, 0.0, 0.0, 0.25]),
    (115.0, [1320.0, 12.0, 0.3, 0.15]),
    (130.0, [1450.0, 18.0, 0.5, 0.1]),
];

/// The coast's character at one bearing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Coast {
    /// Distance of the shore from the cove's centre (m).
    pub radius: f64,
    /// Cliff height (m) and how much of a cliff, 0 to 1.
    pub cliff_height: f32,
    pub cliff: f32,
    /// How high the land behind rises, a share of the tallest mountains.
    pub relief: f32,
}

/// How far clockwise of the north-west headland a bearing lies, in [0, 2π).
fn round_from_headland(a: f64) -> f64 {
    (a - LAND_FROM).rem_euclid(TAU)
}

/// The coast at bearing `a` from the cove's centre; past the arc's ends, the end's.
pub fn coast(a: f64) -> Coast {
    let along = round_from_headland(a);
    let along = if along <= LAND_SPAN {
        along
    } else if along - LAND_SPAN < TAU - along {
        LAND_SPAN
    } else {
        0.0
    };
    let at = |i: usize| round_from_headland(deg(COAST[i].0));
    let mut i = 0;
    while i + 2 < COAST.len() && at(i + 1) <= along {
        i += 1;
    }
    let (a0, a1) = (at(i), at(i + 1));
    let t = ((along - a0) / (a1 - a0)).clamp(0.0, 1.0);
    let t = t * t * (3.0 - 2.0 * t);
    let v: [f64; 4] =
        std::array::from_fn(|k| COAST[i].1[k] + (COAST[i + 1].1[k] - COAST[i].1[k]) * t);
    Coast {
        radius: v[0],
        cliff_height: v[1] as f32,
        cliff: v[2] as f32,
        relief: v[3] as f32,
    }
}

/// How far inland a world point lies from the cove's shore (m, negative out at sea), before
/// the shore's own noise, and the coast there.
pub fn inland(x: f64, z: f64) -> (f64, Coast) {
    let r = x.hypot(z);
    let a = azimuth(x, z);
    let c = coast(a);
    let along = round_from_headland(a);
    let outside = if along <= LAND_SPAN {
        0.0
    } else {
        (along - LAND_SPAN).min(TAU - along)
    };
    (r - c.radius - outside * r * HEADLAND_TAPER, c)
}

/// The ship's round: an ellipse about this centre (m, east and north), these semi-axes (m,
/// east-west and north-south), at this speed (m/s, about two knots), starting at this phase.
const ROUND_CENTRE: (f64, f64) = (0.0, -50.0);
const ROUND_AXES: (f64, f64) = (380.0, 230.0);
pub const SPEED: f64 = 1.03;
const ROUND_PHASE: f64 = 0.6;

/// Where the ship is at `time`, in world metres (x, z). It goes round anticlockwise as seen
/// from above, so the land arc is mostly to port.
pub fn ship_position(time: f64) -> (f64, f64) {
    let omega = SPEED / (0.5 * (ROUND_AXES.0 + ROUND_AXES.1));
    let phase = ROUND_PHASE + omega * time;
    let (s, c) = phase.sin_cos();
    (
        ROUND_CENTRE.0 + ROUND_AXES.0 * c,
        ROUND_CENTRE.1 + ROUND_AXES.1 * s,
    )
}

/// The ship's heading at `time`: along its round.
pub fn ship_heading(time: f64) -> f64 {
    let (a, b) = (ship_position(time - 0.5), ship_position(time + 0.5));
    azimuth(b.0 - a.0, b.1 - a.1)
}

/// The eye rests towards the land: a world azimuth easing slowly between the north-north-west
/// and the east-north-east, over the cliffs and the mountains behind them, its right-hand
/// side reaching the beaches.
const REST_CENTRE: f64 = deg(35.0);
const REST_SWING: f64 = deg(40.0);
const REST_PERIOD: f64 = 290.0;

/// Where the eye rests at `time`, as a world azimuth.
pub fn rest_azimuth(time: f64) -> f32 {
    (REST_CENTRE + REST_SWING * (time / REST_PERIOD * TAU).sin()) as f32
}

/// On runs whose cove faces the low sun, the land behind the eastern beaches lies low: a
/// coastal plain between these bearings (degrees), full between the inner two and easing
/// out to the outer two, with the mountains either side.
const PLAIN: [f64; 4] = [58.0, 74.0, 112.0, 128.0];

/// How much of the coastal plain is at bearing `a` (world azimuth from the cove's centre):
/// 0 outside it, 1 across its middle.
pub fn plain_share(a: f64) -> f32 {
    let d = a.rem_euclid(TAU);
    let ease = |e0: f64, e1: f64, x: f64| {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let (p0, p1, p2, p3) = (deg(PLAIN[0]), deg(PLAIN[1]), deg(PLAIN[2]), deg(PLAIN[3]));
    (ease(p0, p1, d) * (1.0 - ease(p2, p3, d))) as f32
}

/// Whether bearing `a` (world azimuth) looks from the cove out to open sea.
pub fn seaward(a: f64) -> bool {
    round_from_headland(a) > LAND_SPAN
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_compass_puts_cliffs_north_beaches_east_and_open_sea_south() {
        let at = |d: f64| coast(deg(d));
        assert!(at(0.0).cliff > 0.99 && at(0.0).cliff_height > 120.0);
        assert!(at(310.0).cliff > 0.99 && at(310.0).cliff_height < at(0.0).cliff_height);
        assert!(at(65.0).cliff > 0.6);
        assert!(at(95.0).cliff < 0.01 && at(95.0).cliff_height < 1.0);
        for d in [140.0, 180.0, 240.0, 290.0] {
            assert!(seaward(deg(d)), "{d}");
        }
        for d in [305.0, 0.0, 60.0, 95.0, 125.0] {
            assert!(!seaward(deg(d)), "{d}");
        }
        // Land along the arc, sea past its ends far out.
        let point = |d: f64, r: f64| {
            let (s, c) = deg(d).sin_cos();
            inland(s * r, c * r).0
        };
        assert!(point(0.0, 2500.0) > 0.0 && point(0.0, 1000.0) < 0.0);
        assert!(point(200.0, 15_000.0) < 0.0 && point(250.0, 15_000.0) < 0.0);
        // A headland narrows out to sea.
        assert!(point(298.0, 3000.0) > 0.0 && point(285.0, 3000.0) < 0.0);
    }

    #[test]
    fn the_ship_rounds_the_cove_slowly_and_the_eye_rests_on_the_land() {
        let (mut nearest, mut farthest) = (f64::MAX, 0.0f64);
        let mut last = ship_position(0.0);
        let round = TAU * 0.5 * (ROUND_AXES.0 + ROUND_AXES.1) / SPEED;
        for k in 1..=2000 {
            let t = round * f64::from(k) / 2000.0;
            let (x, z) = ship_position(t);
            let speed = (x - last.0).hypot(z - last.1) / (round / 2000.0);
            assert!((0.5..1.6).contains(&speed), "{speed} m/s");
            last = (x, z);
            // The nearest shore, along every bearing round the land arc.
            let shore = (0..=190)
                .map(|d| {
                    let a = LAND_FROM + deg(f64::from(d));
                    let (s, c) = a.sin_cos();
                    let mut r = 0.0;
                    while inland(x + s * r, z + c * r).0 < 0.0 && r < 20_000.0 {
                        r += 10.0;
                    }
                    r
                })
                .fold(f64::MAX, f64::min);
            nearest = nearest.min(shore);
            farthest = farthest.max(shore);
            let rest = f64::from(rest_azimuth(t));
            assert!(!seaward(rest), "rest {}", rest.to_degrees());
        }
        assert!(
            nearest >= 820.0 && farthest <= 1460.0,
            "{nearest} {farthest}"
        );
    }
}
