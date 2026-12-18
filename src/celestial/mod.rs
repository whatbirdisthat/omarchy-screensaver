//! The real sky, as plain data: where the sun, the moon, the planets and the stars are for an
//! observer at a place and an instant, and which constellation lines join which stars.
//!
//! Self-contained: nothing here knows about any effect's drawing or state. Inputs are an
//! observer's latitude and longitude (degrees, north and east positive) and a UTC instant
//! (Unix seconds); outputs are altitudes and azimuths (degrees, azimuth clockwise from north),
//! magnitudes, colours and phases. Everything per frame is arithmetic on stack values: no
//! allocation. The location resolver reads the system's time zone once, offline.
//!
//! Accuracy is what a screensaver needs: the sun to about 0.01 degrees, the moon to a few
//! tenths, the planets to a few tenths (JPL's approximate Keplerian elements, 1800-2050),
//! stars from the catalogue's J2000 places precessed to the date.

pub mod coords;
pub mod galaxy;
pub mod location;
pub mod moon;
pub mod planets;
pub mod stars;
pub mod sun;
pub mod time;

pub use coords::{Equatorial, Horizontal};
pub use location::{Observer, observer_from_system, parse_location};

/// Degrees to radians and back.
pub(crate) fn rad(degrees: f64) -> f64 {
    degrees.to_radians()
}

pub(crate) fn deg(radians: f64) -> f64 {
    radians.to_degrees()
}

/// An angle in degrees wrapped to [0, 360).
pub(crate) fn wrap360(degrees: f64) -> f64 {
    degrees.rem_euclid(360.0)
}
