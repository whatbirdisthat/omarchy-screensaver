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

/// A [`View`] on a buffer of a given size: pixel rays and projections. The pinhole model
/// treats pitch as a shift of the horizon, which holds for the small pitches used.
#[derive(Clone, Copy, Debug)]
pub struct Projector {
    pub yaw: f32,
    /// Focal length in pixels.
    pub focal: f32,
    /// The centre column.
    pub cx: f32,
    /// The horizon's row, fractional.
    pub horizon: f32,
}

impl Projector {
    pub fn new(view: &View, width: usize, height: usize) -> Self {
        let focal = width as f32 / 2.0 / (view.fov / 2.0).tan();
        Self {
            yaw: view.yaw,
            focal,
            cx: width as f32 / 2.0,
            horizon: height as f32 * view.horizon_y + focal * view.pitch.tan(),
        }
    }

    /// The ray through a pixel position, as the tangent of its azimuth off the view centre and
    /// the tangent of its elevation.
    pub fn ray(&self, x: f32, y: f32) -> (f32, f32) {
        let dx = (x - self.cx) / self.focal;
        let tan_el = (self.horizon - y) / self.focal / (1.0 + dx * dx).sqrt();
        (dx, tan_el)
    }

    /// Where a direction (world azimuth, tangent of elevation) lands on screen, if it is in
    /// front of the camera.
    pub fn project(&self, azimuth: f32, tan_el: f32) -> Option<(f32, f32)> {
        let a = wrap_angle(azimuth - self.yaw);
        if a.abs() >= 1.5 {
            return None;
        }
        let x = self.cx + self.focal * a.tan();
        let y = self.horizon - self.focal * tan_el / a.cos();
        Some((x, y))
    }
}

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
    fn angles_wrap() {
        assert!((wrap_angle(7.0) - (7.0 - TAU)).abs() < 1e-5);
        assert!((wrap_angle(-4.0) - (-4.0 + TAU)).abs() < 1e-5);
        assert_eq!(wrap_angle(0.5), 0.5);
    }
}
