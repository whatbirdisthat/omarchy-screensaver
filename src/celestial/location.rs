//! Where the observer is: from an explicit `lat,lon`, or from the system's time zone, looked
//! up in the tz database's `zone1970.tab` (the zone's principal city). Offline: it reads only
//! local files, once.

use std::path::Path;

/// An observer's latitude and longitude, degrees, north and east positive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observer {
    pub latitude: f64,
    pub longitude: f64,
}

/// `lat,lon` in decimal degrees, north and east positive, e.g. `-37.8,145.0`.
pub fn parse_location(text: &str) -> Option<Observer> {
    let (lat, lon) = text.split_once(',')?;
    let (latitude, longitude) = (
        lat.trim().parse::<f64>().ok()?,
        lon.trim().parse::<f64>().ok()?,
    );
    ((-90.0..=90.0).contains(&latitude) && (-180.0..=180.0).contains(&longitude)).then_some(
        Observer {
            latitude,
            longitude,
        },
    )
}

/// The observer from the system's time zone: `TZ` if it names a zone, else where
/// `/etc/localtime` links, looked up in `/usr/share/zoneinfo/zone1970.tab`. None when the zone
/// or the table cannot be found.
pub fn observer_from_system() -> Option<Observer> {
    let zone = std::env::var("TZ")
        .ok()
        .map(|tz| tz.trim_start_matches(':').to_owned())
        .filter(|tz| tz.contains('/'))
        .or_else(|| zone_of_link(Path::new("/etc/localtime")))?;
    let table = std::fs::read_to_string("/usr/share/zoneinfo/zone1970.tab").ok()?;
    observer_in_table(&table, &zone)
}

/// The zone name a localtime link points at: the path after `zoneinfo/`.
fn zone_of_link(link: &Path) -> Option<String> {
    let target = std::fs::read_link(link).ok()?;
    let text = target.to_str()?;
    let (_, zone) = text.split_once("zoneinfo/")?;
    Some(zone.to_owned())
}

/// The observer for `zone` in a `zone1970.tab` table's text.
pub fn observer_in_table(table: &str, zone: &str) -> Option<Observer> {
    table
        .lines()
        .filter(|line| !line.starts_with('#'))
        .find_map(|line| {
            let mut fields = line.split('\t');
            let (_, coords, name) = (fields.next()?, fields.next()?, fields.next()?);
            (name == zone).then(|| parse_iso6709(coords)).flatten()
        })
}

/// ISO 6709 as the tz database writes it: `+DDMM+DDDMM` or `+DDMMSS+DDDMMSS`.
fn parse_iso6709(text: &str) -> Option<Observer> {
    let split = text[1..].find(['+', '-'])? + 1;
    let (lat, lon) = text.split_at(split);
    let part = |s: &str, degree_digits: usize| -> Option<f64> {
        let sign = match s.as_bytes().first()? {
            b'+' => 1.0,
            b'-' => -1.0,
            _ => return None,
        };
        let digits = &s[1..];
        if !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let d = digits.get(..degree_digits)?.parse::<f64>().ok()?;
        let m = digits
            .get(degree_digits..degree_digits + 2)?
            .parse::<f64>()
            .ok()?;
        let s = digits
            .get(degree_digits + 2..)
            .filter(|r| !r.is_empty())
            .map_or(Some(0.0), |r| r.parse::<f64>().ok())?;
        Some(sign * (d + m / 60.0 + s / 3_600.0))
    };
    Some(Observer {
        latitude: part(lat, 2)?,
        longitude: part(lon, 3)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zones_and_overrides_give_places() {
        let table = "# comment\nAU\t-3749+14458\tAustralia/Melbourne\tVictoria\n\
                     US\t+404251-0740023\tAmerica/New_York\tEastern (most areas)\n";
        let melbourne = observer_in_table(table, "Australia/Melbourne").unwrap();
        assert!(
            (melbourne.latitude + 37.816_667).abs() < 1e-5,
            "{melbourne:?}"
        );
        assert!(
            (melbourne.longitude - 144.966_667).abs() < 1e-5,
            "{melbourne:?}"
        );
        let new_york = observer_in_table(table, "America/New_York").unwrap();
        assert!(
            (new_york.latitude - 40.714_167).abs() < 1e-5,
            "{new_york:?}"
        );
        assert!(
            (new_york.longitude + 74.006_389).abs() < 1e-5,
            "{new_york:?}"
        );
        assert_eq!(observer_in_table(table, "Europe/Nowhere"), None);
        assert_eq!(
            parse_location("-37.8, 145.0"),
            Some(Observer {
                latitude: -37.8,
                longitude: 145.0
            })
        );
        for bad in ["", "91,0", "0,181", "north,east", "-37.8"] {
            assert_eq!(parse_location(bad), None, "{bad}");
        }
    }
}
