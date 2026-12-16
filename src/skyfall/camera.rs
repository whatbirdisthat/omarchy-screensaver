//! The view every layer projects through. Milestone 2's camera is provisional: a slow yaw
//! drift and a small pitch sway, only so parallax shows. Layers depend on [`View`] and
//! [`Projector`] alone, so a real camera only has to change how a [`View`] is made.

use std::f32::consts::TAU;

/// Where the camera looks. Angles are in radians; `horizon_y` is where a level horizon sits,
/// as a fraction of the height from the top.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    /// Azimuth of the view centre; positive turns right.
    pub yaw: f32,
    /// Positive looks up, which moves the horizon down the screen.
    pub pitch: f32,
    /// Not applied yet: the provisional camera never rolls.
    pub roll: f32,
    /// The horizontal field of view.
    pub fov: f32,
    pub horizon_y: f32,
}

/// The provisional yaw swings this far either side of centre, eased by a sine, so its fastest
/// turn is `YAW_SWING * TAU / YAW_PERIOD`: 2 degrees a second.
const YAW_PERIOD: f32 = 60.0;
const YAW_SWING: f32 = 2.0 * (std::f32::consts::PI / 180.0) * YAW_PERIOD / TAU;
const PITCH_PERIOD: f32 = 37.0;
const PITCH_SWING: f32 = 1.5 * (std::f32::consts::PI / 180.0);

impl View {
    pub fn provisional(time: f64) -> Self {
        let phase = |period: f32| (time % f64::from(period)) as f32 / period * TAU;
        Self {
            yaw: YAW_SWING * phase(YAW_PERIOD).sin(),
            pitch: PITCH_SWING * (phase(PITCH_PERIOD) + 1.0).sin(),
            roll: 0.0,
            fov: 70.0_f32.to_radians(),
            horizon_y: 0.70,
        }
    }

    /// The same view with yaw and pitch scaled, for layers that fake depth by turning less or
    /// more than the camera.
    pub fn parallax(&self, factor: f32) -> Self {
        Self {
            yaw: self.yaw * factor,
            pitch: self.pitch * factor,
            ..*self
        }
    }
}

/// A [`View`] on a buffer of a given size: pixel rays and projections. The camera turns by
/// yaw, then pitches about its own horizontal axis; its principal point sits `horizon_y` down
/// the frame, a shifted lens, so a level camera keeps verticals upright. Roll is applied after,
/// to the finished frame.
#[derive(Clone, Copy, Debug)]
pub struct Projector {
    pub yaw: f32,
    pub sin_pitch: f32,
    pub cos_pitch: f32,
    /// Focal length in pixels.
    pub focal: f32,
    /// The principal point: the centre column, and the row a level camera's horizon sits on.
    pub cx: f32,
    pub cy: f32,
    /// The horizon's row, fractional: a straight line across the frame.
    pub horizon: f32,
}

impl Projector {
    pub fn new(view: &View, width: usize, height: usize) -> Self {
        let focal = width as f32 / 2.0 / (view.fov / 2.0).tan();
        let cy = height as f32 * view.horizon_y;
        let (sin_pitch, cos_pitch) = view.pitch.sin_cos();
        Self {
            yaw: view.yaw,
            sin_pitch,
            cos_pitch,
            focal,
            cx: width as f32 / 2.0,
            cy,
            horizon: cy + focal * sin_pitch / cos_pitch,
        }
    }

    /// The same view on a buffer with `dx`, `dy` more pixels before its first column and row.
    pub fn shifted(&self, dx: f32, dy: f32) -> Self {
        Self {
            cx: self.cx + dx,
            cy: self.cy + dy,
            horizon: self.horizon + dy,
            ..*self
        }
    }

    /// The same view on a buffer `factor` times smaller each way.
    pub fn scaled(&self, factor: f32) -> Self {
        Self {
            focal: self.focal / factor,
            cx: self.cx / factor,
            cy: self.cy / factor,
            horizon: self.horizon / factor,
            ..*self
        }
    }

    /// A pixel row's ray, before the yaw, as (up, forward) per unit across: the ray through
    /// pixel (x, y) is `(dx, up, forward)` with `dx = (x - cx) / focal`. Both hold along the
    /// whole row, since the pitch turns the camera about its horizontal axis.
    pub fn row_ray(&self, y: f32) -> (f32, f32) {
        let dy = (self.cy - y) / self.focal;
        (
            dy * self.cos_pitch + self.sin_pitch,
            self.cos_pitch - dy * self.sin_pitch,
        )
    }

    /// The ray through a pixel position, as the tangent of its azimuth off the view centre and
    /// the tangent of its elevation.
    pub fn ray(&self, x: f32, y: f32) -> (f32, f32) {
        let dx = (x - self.cx) / self.focal;
        let (up, forward) = self.row_ray(y);
        (dx / forward, up / (dx * dx + forward * forward).sqrt())
    }

    /// The tangent of the widest horizontal angle off the view centre that a frame `height`
    /// rows tall shows: a pitched frustum reaches wider along its lower or upper edge.
    pub fn half_width_tan(&self, height: f32) -> f32 {
        let across = self.cx / self.focal;
        [0.0, height]
            .iter()
            .map(|&y| {
                let (_, forward) = self.row_ray(y);
                if forward > 0.02 {
                    across / forward
                } else {
                    50.0
                }
            })
            .fold(across, f32::max)
    }

    /// Where a direction relative to the yaw, (right, up, forward), lands on screen, with its
    /// depth along the view, if it is in front of the camera.
    pub fn project_local(&self, right: f32, up: f32, forward: f32) -> Option<(f32, f32, f32)> {
        let depth = up * self.sin_pitch + forward * self.cos_pitch;
        if depth <= 1e-6 {
            return None;
        }
        let rise = up * self.cos_pitch - forward * self.sin_pitch;
        let inv = 1.0 / depth;
        Some((
            self.cx + self.focal * right * inv,
            self.cy - self.focal * rise * inv,
            depth,
        ))
    }

    /// Where a direction (world azimuth, tangent of elevation) lands on screen, if it is in
    /// front of the camera.
    pub fn project(&self, azimuth: f32, tan_el: f32) -> Option<(f32, f32)> {
        let (sin_a, cos_a) = wrap_angle(azimuth - self.yaw).sin_cos();
        self.project_local(sin_a, tan_el, cos_a)
            .filter(|&(_, _, depth)| depth > NEAR_DEPTH)
            .map(|(x, y, _)| (x, y))
    }
}

/// The most the finished frame turns, either way, in radians: the hull's roll as the eye
/// sees it is held to this, so a fixed zoom keeps a turned frame's corners filled.
pub const MAX_TILT: f32 = 3.0 * std::f32::consts::PI / 180.0;

/// The margin, in canvas pixels each side (even, so it halves exactly), that a turn of up to
/// [`MAX_TILT`] brings into view on a `width` x `height` canvas: a corner's reach across turns
/// into the other axis.
pub fn roll_margin(width: usize, height: usize) -> (usize, usize) {
    let s = MAX_TILT.sin();
    let even = |v: f32| ((v.ceil() as usize + 2) + 1) & !1;
    (even(s * height as f32 / 2.0), even(s * width as f32 / 2.0))
}

/// The finished frame's roll. The frame is drawn unturned with a margin round it, in
/// "frame" coordinates (canvas pixels offset by the margin); a canvas point shows the frame
/// point `centre + margin + [[1, s], [-s, 1]] (point - centre)`, with `s` the sine of the
/// turn: an exact turn, enlarged by `sqrt(1 + s²)`, 0.14% at 3 degrees. Along a canvas row
/// the frame column advances one pixel per pixel, so a row is runs of doubled pixels from
/// one frame row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Roll {
    pub s: f32,
    /// The canvas centre.
    pub cx: f32,
    pub cy: f32,
    /// The frame's margin, in canvas pixels.
    pub mx: f32,
    pub my: f32,
}

impl Roll {
    /// A turn by `roll` radians (positive turns the picture clockwise), clamped to
    /// [`MAX_TILT`], over a frame with `margin` canvas pixels each side.
    pub fn new(roll: f32, width: usize, height: usize, margin: (usize, usize)) -> Self {
        Self {
            s: roll.clamp(-MAX_TILT, MAX_TILT).sin(),
            cx: width as f32 / 2.0,
            cy: height as f32 / 2.0,
            mx: margin.0 as f32,
            my: margin.1 as f32,
        }
    }

    /// The frame point a canvas point shows.
    pub fn to_frame(&self, x: f32, y: f32) -> (f32, f32) {
        let (dx, dy) = (x - self.cx, y - self.cy);
        (
            self.cx + self.mx + dx + self.s * dy,
            self.cy + self.my + dy - self.s * dx,
        )
    }

    /// Where a frame point lands on the canvas.
    pub fn to_canvas(&self, x: f32, y: f32) -> (f32, f32) {
        let (a, b) = (x - self.cx - self.mx, y - self.cy - self.my);
        let inv = 1.0 / (1.0 + self.s * self.s);
        (
            self.cx + (a - self.s * b) * inv,
            self.cy + (self.s * a + b) * inv,
        )
    }
}

/// Directions this close to side-on, as depth per unit of horizontal reach, are left out:
/// they would land far off any frame.
pub const NEAR_DEPTH: f32 = 0.07;

/// An angle wrapped into [-π, π).
pub fn wrap_angle(a: f32) -> f32 {
    (a + std::f32::consts::PI).rem_euclid(TAU) - std::f32::consts::PI
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_provisional_camera_turns_slowly_and_smoothly() {
        let mut fastest = 0.0f32;
        let mut previous = View::provisional(0.0);
        for i in 1..=12_000 {
            let view = View::provisional(i as f64 / 120.0);
            fastest = fastest.max((view.yaw - previous.yaw).abs() * 120.0);
            assert!((view.pitch - previous.pitch).abs() * 120.0 < 0.01);
            previous = view;
        }
        let degrees = fastest.to_degrees();
        assert!(
            (1.9..=2.01).contains(&degrees),
            "fastest yaw {degrees} deg/s"
        );
    }

    #[test]
    fn projecting_a_ray_returns_to_its_pixel() {
        let view = View {
            yaw: 0.3,
            pitch: 0.02,
            ..View::provisional(0.0)
        };
        let p = Projector::new(&view, 960, 540);
        for (x, y) in [(10.5, 20.5), (480.0, 100.0), (900.5, 370.0)] {
            let (dx, tan_el) = p.ray(x, y);
            let (px, py) = p.project(view.yaw + dx.atan(), tan_el).unwrap();
            assert!(
                (px - x).abs() < 1e-2 && (py - y).abs() < 1e-2,
                "{x},{y} -> {px},{py}"
            );
        }
        assert!(p.project(view.yaw + 3.0, 0.1).is_none());
        // Looking up moves the horizon down.
        assert!(p.horizon > 540.0 * 0.70);
    }

    #[test]
    fn a_pitched_camera_round_trips_and_keeps_the_horizon_level() {
        for pitch in [-0.3f32, 0.0, 0.2, 0.7] {
            let view = View {
                yaw: -0.4,
                pitch,
                ..View::provisional(0.0)
            };
            let p = Projector::new(&view, 960, 540);
            for (x, y) in [(10.5, 20.5), (480.0, 100.0), (900.5, 370.0), (300.0, 530.0)] {
                let (tan_a, tan_el) = p.ray(x, y);
                let Some((px, py)) = p.project(view.yaw + tan_a.atan(), tan_el) else {
                    continue;
                };
                assert!(
                    (px - x).abs() < 2e-2 && (py - y).abs() < 2e-2,
                    "pitch {pitch}: {x},{y} -> {px},{py}"
                );
            }
            // The level horizon is a straight row: elevation zero all along it.
            for x in [0.0, 333.0, 959.0] {
                let (_, tan_el) = p.ray(x, p.horizon);
                assert!(tan_el.abs() < 1e-4, "pitch {pitch}: {tan_el} at x {x}");
            }
        }
    }

    #[test]
    fn a_turned_frame_maps_back_and_its_margin_covers_the_corners() {
        let (w, h) = (1920usize, 1080usize);
        let margin = roll_margin(w, h);
        assert!(margin.0.is_multiple_of(2) && margin.1.is_multiple_of(2));
        for roll in [-0.2f32, -0.03, 0.0, 0.02, MAX_TILT] {
            let r = Roll::new(roll, w, h, margin);
            for (x, y) in [
                (0.0, 0.0),
                (1920.0, 1080.0),
                (0.0, 1080.0),
                (1920.0, 0.0),
                (400.5, 900.25),
            ] {
                let (fx, fy) = r.to_frame(x, y);
                let (bx, by) = r.to_canvas(fx, fy);
                assert!(
                    (bx - x).abs() < 1e-2 && (by - y).abs() < 1e-2,
                    "{roll}: {x},{y}"
                );
                // Every canvas point shows a point inside the frame and its margin.
                let (fw, fh) = ((w + 2 * margin.0) as f32, (h + 2 * margin.1) as f32);
                assert!(
                    (0.0..=fw).contains(&fx) && (0.0..=fh).contains(&fy),
                    "{roll}: {fx},{fy}"
                );
            }
        }
    }

    #[test]
    fn angles_wrap() {
        assert!((wrap_angle(7.0) - (7.0 - TAU)).abs() < 1e-5);
        assert!((wrap_angle(-4.0) - (-4.0 + TAU)).abs() < 1e-5);
        assert_eq!(wrap_angle(0.5), 0.5);
    }
}
