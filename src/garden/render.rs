//! Drawing the garden, the skyfall way: the sky and the land in chunky 2x2 pixels at half the
//! output's resolution with a depth per pixel, doubled into the canvas, then full-resolution
//! anti-aliased (Wu) lines for the stones' outlines and the ash limbs, depth-tested
//! against the land, and the clock on top. Buffers are made at a new size; a frame allocates
//! nothing.

use std::{
    f32::consts::TAU,
    sync::{Barrier, Mutex, RwLock},
    time::Instant,
};

use super::{
    camera::{Drift, Pose},
    clouds,
    flora::Segment,
    glass,
    heavens::{self, SkyGlow},
    pool::Pool,
    scene::{Ground, Stone, Wall},
    sky::Light,
};
use crate::skyfall::{
    clouds::QuarterRow,
    fb::{Fb, MAX_BANDS, Starts, costed_starts, split_bands, upscale_rows},
    palette::{bayer_threshold, cap_luma, dither_pixel},
    vector::{Band, End, line},
};

/// Bearings and distance bands of each skyline table.
const SECTORS: usize = 360;
const RING: f32 = 10.0;
const RINGS: usize = 130;
/// Skyline anchors along the camera's loop, about this far apart, metres.
const ANCHOR_SPACING: f64 = 4.0;
/// Within this of the middle only fine-grid cells are used; beyond, far ones may be.
const FINE_RADIUS: f32 = Ground::FINE_REACH;

/// For anchors along the camera's loop, and from each one for every bearing and distance band,
/// the highest the surface gets from that distance outwards, widened over the bearings an eye
/// near the anchor could be looking along. Lets a column stop marching once nothing further on
/// could rise above what it has already drawn, without changing a pixel. Built once.
pub struct Skyline {
    anchors: Vec<[f32; 2]>,
    /// The eye is within this of its nearest anchor wherever it is on the loop.
    radius: f32,
    /// SECTORS * RINGS per anchor.
    ceiling: Vec<f32>,
}

fn sector(bearing: f32) -> usize {
    let s = (bearing.rem_euclid(TAU) / TAU * SECTORS as f32) as usize;
    s.min(SECTORS - 1)
}

impl Skyline {
    pub fn new(ground: &Ground, drift: &Drift) -> Self {
        // The march goes FAR from an eye within the loop's reach; the far grid must cover that,
        // or its clamped edge would stand for points beyond it.
        debug_assert!(FAR + drift.reach() as f32 + 12.0 < 1240.0);
        let length = drift.length();
        let n = ((length / ANCHOR_SPACING).ceil() as usize).max(1);
        let spacing = length / n as f64;
        let anchors: Vec<[f32; 2]> = (0..n)
            .map(|k| {
                let p = drift.point_at(k as f64 * spacing);
                [p[0] as f32, p[1] as f32]
            })
            .collect();
        // Half the spacing along the loop is at most that far in a straight line.
        let radius = (spacing / 2.0) as f32 + 0.05;
        let fine_slack = 2.0 * std::f32::consts::SQRT_2 + 0.01;
        let far_slack = 8.2 * std::f32::consts::SQRT_2 + 0.01;
        let width = TAU / SECTORS as f32;
        let vertices: Vec<(f32, f32, f32, f32)> = ground.vertices().collect();
        let mut ceiling = vec![f32::INFINITY; n * SECTORS * RINGS];
        let mut raw = vec![f32::NEG_INFINITY; SECTORS * RINGS];
        for (a, anchor) in anchors.iter().enumerate() {
            raw.fill(f32::NEG_INFINITY);
            for &(x, z, h, slack) in &vertices {
                let (dx, dz) = (x - anchor[0], z - anchor[1]);
                // Filed at the farthest a point of a cell it corners could be: a query at any
                // nearer distance then reaches it in the outward maxima.
                let r = dx.hypot(dz) + slack;
                let ring = ((r / RING) as usize).min(RINGS - 1);
                let at = sector(dz.atan2(dx)) * RINGS + ring;
                raw[at] = raw[at].max(h);
            }
            for s in 0..SECTORS {
                for k in (0..RINGS - 1).rev() {
                    raw[s * RINGS + k] = raw[s * RINGS + k].max(raw[s * RINGS + k + 1]);
                }
            }
            let table = &mut ceiling[a * SECTORS * RINGS..(a + 1) * SECTORS * RINGS];
            for k in 0..RINGS {
                let r = k as f32 * RING;
                // A point r or more from the anchor, seen from an eye within `radius` of it, and
                // its cell's corners within the cell's slack, lie within these angles of the
                // eye's bearing: fine cells nearer than FINE_RADIUS from the middle, far beyond.
                let near = radius + fine_slack;
                let far_r = r.max(FINE_RADIUS - radius - 30.0);
                let far = radius + far_slack;
                if near >= r || far >= far_r {
                    continue;
                }
                let angle = (near / r).asin().max((far / far_r).asin());
                let span = (angle / width).ceil() as isize + 1;
                for s in 0..SECTORS {
                    let mut highest = f32::NEG_INFINITY;
                    for d in -span..=span {
                        let t = (s as isize + d).rem_euclid(SECTORS as isize) as usize;
                        highest = highest.max(raw[t * RINGS + k]);
                    }
                    table[s * RINGS + k] = highest;
                }
            }
        }
        Self {
            anchors,
            radius,
            ceiling,
        }
    }

    /// The table for an eye at (x, z): its nearest anchor's, if the eye is near enough to it.
    fn table(&self, x: f32, z: f32) -> Option<(&[f32], [f32; 2])> {
        let (a, anchor) = self.anchors.iter().enumerate().min_by(|p, q| {
            let d = |c: &[f32; 2]| (c[0] - x).hypot(c[1] - z);
            d(p.1).total_cmp(&d(q.1))
        })?;
        ((anchor[0] - x).hypot(anchor[1] - z) <= self.radius).then(|| {
            (
                &self.ceiling[a * SECTORS * RINGS..(a + 1) * SECTORS * RINGS],
                *anchor,
            )
        })
    }

    /// From `table`, the highest the surface gets anywhere `distance` or more from the eye
    /// along `bearing` (radians from east, anticlockwise); infinite when too near to say.
    fn above(&self, table: &[f32], bearing: f32, distance: f32) -> f32 {
        let r = distance - self.radius;
        if r <= 0.0 {
            return f32::INFINITY;
        }
        let ring = ((r / RING) as usize).min(RINGS - 1);
        table[sector(bearing) * RINGS + ring]
    }
}

/// How far round the eye the ground is checked for where the land's march can begin, metres.
const NEAR_GROUND: f32 = 8.0;

/// The land's next sample along a column: steps grow with distance, as a pixel's footprint.
fn next_sample(z: f32) -> f32 {
    0.04 + z * 1.03
}

/// The view's horizontal field, radians.
pub const FIELD: f32 = 1.31; // 75 degrees
/// A 4x4 ordered dither in sixteenths, for the sky pass's lookups between table cells.
const DITHER16: [[u8; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];
/// The most the view tilts, up or down: 58 degrees, so a raised frame's top stays short of
/// the zenith.
pub const MOST_PITCH: f32 = 1.012;
/// Nothing nearer the eye than this is drawn, metres.
pub(super) const NEAR: f32 = 0.15;
/// How far the land is marched, metres.
const FAR: f32 = 1200.0;
/// Sky pixels whose clouds are sampled at a time.
const CLOUD_CHUNK: usize = 128;
/// The pools of moss light on the ground, out to MOSS_REACH metres, sRGB at full glow.
const MOSS_REACH: f32 = 30.0;
const MOSS: [f32; 3] = [12.0, 34.0, 16.0];
/// The glass ruin: what shows through a block, its dim reflection of the light, the moss
/// light on its tops and the glow in the cracks between blocks, sRGB at full glow.
const RUIN_TINT: [f32; 3] = [0.34, 0.3, 0.4];
const RUIN_REFLECT: f32 = 0.22;
const RUIN_MOSS: [f32; 3] = [16.0, 52.0, 26.0];
const RUIN_CRACK: [f32; 3] = [150.0, 90.0, 40.0];
const RUIN_TOP: [f32; 3] = [50.0, 150.0, 80.0];
/// The most threads the land march uses.
pub const MAX_THREADS: usize = 4;
/// The sky's wash, glow and all, eases off above SKY_KNEE luma towards SKY_CEILING: a large
/// glowing area keeps to the 33-35 % rule whatever the light's own peak.
const SKY_KNEE: f32 = 0.27;
pub(super) const SKY_CEILING: f32 = 0.345;
/// Only the sun's small core may be brighter than the sky's ceiling, and never above this.
pub(super) const DISC_CEILING: f32 = 0.37;
/// No line, however lit, is brighter than this: under the sky's ceiling.
pub(super) const LINE_CEILING: f32 = 0.32;

/// `rgb` with its luma eased above SKY_KNEE so that it never reaches SKY_CEILING, and is
/// unchanged below: smooth, so a gradient stays a gradient rather than a flat plateau.
#[cfg(test)]
fn soften_sky(rgb: [f32; 3]) -> [f32; 3] {
    let k = sky_ease(luma(rgb));
    rgb.map(|c| c * k)
}

/// Luma (0..1) of an sRGB colour in 0..255.
fn luma(rgb: [f32; 3]) -> f32 {
    (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255.0
}

/// What [`soften_sky`] scales a colour of luma `y` by: 1 up to the knee. Branchless, so the
/// sky's loop can vectorise.
fn sky_ease(y: f32) -> f32 {
    let over = (y - SKY_KNEE).max(0.0);
    let eased = SKY_KNEE + over / (1.0 + over * (1.0 / (SKY_CEILING - SKY_KNEE)));
    (eased / y.max(1e-6)).min(1.0)
}

/// The frame's buffers, sized to the canvas.
pub struct Buffers {
    pub fb: Fb,
    /// Each half-resolution pixel's distance along the view; the sky is infinitely far.
    pub depth: Vec<f32>,
    /// The sky's colour on each half-resolution row, and its glow's strength on each column.
    sky_rows: Vec<[f32; 3]>,
    glow_rows: Vec<f32>,
    glow_columns: Vec<f32>,
    /// Per half-resolution column, the rows above this one are left to the sky by the land.
    open: Vec<usize>,
    /// Per half-resolution row, about what the sky costs to fill: its open pixels and a little.
    sky_cost: Vec<f32>,
    /// Per half-resolution column, its azimuth's degree, and how a row's tangent of
    /// elevation shrinks off the middle: for looking up the Milky Way.
    sky_azimuth: Vec<u16>,
    sky_slant: Vec<f32>,
    /// Column-major scratch for the threaded land march: pixels and depths.
    columns: Vec<u32>,
    column_depth: Vec<f32>,
    size: (usize, usize),
}

impl Buffers {
    pub fn new() -> Self {
        Self {
            fb: Fb::for_canvas(1, 1),
            depth: Vec::new(),
            sky_rows: Vec::new(),
            glow_rows: Vec::new(),
            glow_columns: Vec::new(),
            open: Vec::new(),
            sky_cost: Vec::new(),
            sky_azimuth: Vec::new(),
            sky_slant: Vec::new(),
            columns: Vec::new(),
            column_depth: Vec::new(),
            size: (0, 0),
        }
    }

    /// Makes the buffers for a `width` x `height` canvas, if they are not that size already.
    pub fn fit(&mut self, width: usize, height: usize) {
        if self.size == (width, height) {
            return;
        }
        self.fb = Fb::for_canvas(width, height);
        let (w, h) = (self.fb.width, self.fb.height);
        self.depth = vec![f32::INFINITY; w * h];
        self.sky_rows = vec![[0.0; 3]; h];
        self.glow_rows = vec![0.0; h];
        self.glow_columns = vec![0.0; w];
        self.open = vec![h; w];
        self.sky_cost = vec![0.0; h + 1];
        self.sky_azimuth = vec![0; w];
        self.sky_slant = vec![1.0; w];
        self.columns = vec![0; w * h];
        self.column_depth = vec![f32::INFINITY; w * h];
        self.size = (width, height);
    }
}

impl Buffers {
    /// How far down the sky shows anywhere: the rows below are all land.
    pub fn sky_extent(&self) -> usize {
        self.open.iter().copied().max().unwrap_or(0)
    }
}

impl Default for Buffers {
    fn default() -> Self {
        Self::new()
    }
}

/// The camera, set up for one frame at half resolution.
#[derive(Clone, Copy)]
///
/// The pitch turns the view truly about its centre column, but every column stays one bearing,
/// a vertical plane, so the land's columns, the trunks' uprights and the sky's tables all hold
/// at any pitch; the columns close in by the pitch's cosine, so the middle of a raised view is
/// as wide as it is tall. Level, it is the plain pinhole.
pub struct View {
    pub eye: [f32; 3],
    pub forward: [f32; 3],
    pub right: [f32; 3],
    /// Focal length in half-resolution pixels.
    pub focal: f32,
    pub centre_x: f32,
    /// The row a level view's horizon would sit on: the frame's middle.
    pub centre_y: f32,
    /// The horizon's row, moved by the pitch.
    pub horizon: f32,
    pub yaw: f32,
    pub pitch: f32,
    /// The pitch's tangent and cosine.
    tan_pitch: f32,
    cos_pitch: f32,
}

impl View {
    pub fn new(pose: &Pose, half_width: usize, half_height: usize) -> Self {
        let focal = half_width as f32 / (2.0 * (FIELD / 2.0).tan());
        let (s, c) = pose.yaw.sin_cos();
        let pitch = pose.pitch.clamp(-MOST_PITCH, MOST_PITCH);
        let centre_y = half_height as f32 / 2.0;
        Self {
            eye: [pose.x, pose.y, pose.z],
            forward: [s, 0.0, c],
            right: [c, 0.0, -s],
            focal,
            centre_x: half_width as f32 / 2.0,
            centre_y,
            horizon: centre_y + focal * pitch.tan(),
            yaw: pose.yaw,
            pitch,
            tan_pitch: pitch.tan(),
            cos_pitch: pitch.cos(),
        }
    }

    /// The row of a ray `rise` up per unit along the view, level: the tangent of its
    /// elevation in its column's plane.
    pub fn row_of(&self, rise: f32) -> f32 {
        let along = (1.0 + rise * self.tan_pitch).max(1.0e-3);
        self.centre_y - self.focal * (rise - self.tan_pitch) / along
    }

    /// The rise of the ray through half-resolution row position `row`: `row_of`'s inverse.
    pub fn rise(&self, row: f32) -> f32 {
        let s = (self.centre_y - row) / self.focal;
        (s + self.tan_pitch) / (1.0 - s * self.tan_pitch).max(1.0e-3)
    }

    /// The tangent of the bearing off the view's of column position `column`.
    pub fn across(&self, column: f32) -> f32 {
        (column - self.centre_x) / (self.focal * self.cos_pitch)
    }

    /// The tangent of the widest bearing off the view's that the frame shows.
    pub fn half_field(&self) -> f32 {
        (FIELD / 2.0).tan() / self.cos_pitch
    }

    /// Half-resolution pixels per metre across, at camera-frame point `c`: by its depth along
    /// the pitched view.
    pub fn scale(&self, c: [f32; 3]) -> f32 {
        self.focal / (c[2] * self.cos_pitch + c[1] * self.cos_pitch * self.tan_pitch).max(NEAR)
    }

    /// A world point in the camera's frame: across (right), up, and along the view.
    pub fn camera(&self, p: [f32; 3]) -> [f32; 3] {
        let d = [p[0] - self.eye[0], p[1] - self.eye[1], p[2] - self.eye[2]];
        [
            d[0] * self.right[0] + d[2] * self.right[2],
            d[1],
            d[0] * self.forward[0] + d[2] * self.forward[2],
        ]
    }

    /// A camera-frame point on the half-resolution buffer: column, row. `c[2]` must be > 0.
    pub fn screen(&self, c: [f32; 3]) -> (f32, f32) {
        (
            self.centre_x + self.focal * self.cos_pitch * c[0] / c[2],
            self.row_of(c[1] / c[2]),
        )
    }
}

fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(super) fn haze(colour: [f32; 3], light: &Light, distance: f32) -> [f32; 3] {
    let t = 1.0 - (-distance / light.haze).exp();
    mix(colour, light.haze_colour, t * light.haze_most)
}

/// The sky over the whole half-resolution buffer: a dithered gradient from the horizon's colour
/// to the zenith's, the sun's glow on its side, its disc when it is up, and the clouds over
/// them. One set of threads draws the clouds' rows and then, once all are drawn, the sky's.
/// Gives the milliseconds until the clouds were drawn.
pub fn sky(
    buffers: &mut Buffers,
    view: &View,
    light: &Light,
    clouds: Option<clouds::Work>,
    stars: Option<SkyGlow>,
    pool: &Pool,
) -> f32 {
    let (w, h) = (buffers.fb.width, buffers.fb.height);
    let sun_elevation = light.altitude.to_radians();
    for y in 0..h {
        let elevation = view.rise(y as f32 + 0.5).atan();
        let t = (elevation / 0.9).clamp(0.0, 1.0);
        let t = t.sqrt();
        buffers.sky_rows[y] = mix(light.horizon, light.zenith, t);
        // The glow hugs the horizon and the sun's height.
        let off = elevation - sun_elevation.max(0.0) * 0.6;
        buffers.glow_rows[y] =
            (-(off * off) / 0.05).exp() * if elevation < -0.05 { 0.0 } else { 1.0 };
    }
    let sun_azimuth = light.azimuth.to_radians();
    for x in 0..w {
        let across = view.across(x as f32 + 0.5);
        let azimuth = view.yaw + across.atan();
        buffers.sky_azimuth[x] =
            ((azimuth.to_degrees().rem_euclid(360.0) * heavens::SUB_CELLS) as usize
                % (heavens::AZ_CELLS * heavens::SUB_CELLS as usize)) as u16;
        buffers.sky_slant[x] = 1.0 / (1.0 + across * across).sqrt();
        let mut d = (azimuth - sun_azimuth).rem_euclid(std::f32::consts::TAU);
        if d > std::f32::consts::PI {
            d = std::f32::consts::TAU - d;
        }
        buffers.glow_columns[x] = (-(d * d) / 0.6).exp();
    }
    // The sun's disc and halo, where it is.
    let towards = light.towards_sun;
    let c = [
        dot(towards, view.right),
        towards[1],
        dot(towards, view.forward),
    ];
    let disc = (c[2] > 0.05 && light.altitude > -1.5).then(|| {
        let (sx, sy) = view.screen(c);
        // The disc is half a degree across; its halo several.
        (sx, sy, (view.focal * 0.0046).max(1.2))
    });
    let disc_colour = cap_luma(
        mix(light.horizon, [255.0, 236.0, 200.0], 0.8),
        light.peak.min(DISC_CEILING),
    );
    let Buffers {
        fb,
        depth,
        sky_rows,
        glow_rows,
        glow_columns,
        open,
        sky_cost,
        sky_azimuth,
        sky_slant,
        ..
    } = buffers;
    let started = Instant::now();
    let showing = clouds.as_ref().map(|c| c.showing);
    let pass = SkyPass {
        width: w,
        sky_rows,
        glow_rows,
        glow_columns,
        open,
        glow: light.glow,
        disc,
        disc_colour,
        fog: light.fog,
        stars: stars.as_ref().map(|g| Stars {
            glow: g,
            azimuth: sky_azimuth,
            slant: sky_slant,
            view,
            milky: g.milky.iter().any(|&c| c > 0.0),
        }),
    };
    // The barrier waits for every share, so there is a band for each.
    let bands = pool.shares();
    assert!(
        bands <= MAX_BANDS,
        "{bands} shares, at most {MAX_BANDS} bands"
    );
    if bands == 1 {
        let rows = clouds.map(|c| {
            c.clouds
                .render_rows(c.quarter, c.width, 0, c.height, &c.frame);
            CloudRows::whole(c.quarter, c.width, c.height)
        });
        let drawn = ms(started);
        pass.band(
            &mut fb.pixels[..w * h],
            &mut depth[..w * h],
            0,
            rows.as_ref().zip(showing),
        );
        return drawn;
    }
    // A row costs its open pixels: columns whose land starts below it.
    sky_cost.fill(0.0);
    for &o in pass.open {
        sky_cost[o.min(h)] += 1.0;
    }
    let mut closed = 0.0;
    for cost in &mut sky_cost[..h] {
        closed += *cost;
        *cost = (w as f32 - closed) + 8.0;
    }
    let sky_cost = &sky_cost[..h];
    let starts = costed_starts(h, bands, |y| sky_cost[y]);
    // Each band draws its share of the cloud rows, cut by their cost, into its own band of
    // the quarter buffer; once every band is done, each blends its share of the sky's rows,
    // reading any cloud band.
    let (field, frame, quarter, qw, qh): (_, _, &mut [[f32; 4]], _, _) = match clouds {
        Some(clouds::Work {
            clouds,
            quarter,
            width,
            height,
            frame,
            ..
        }) => (Some(clouds), Some(frame), quarter, width, height),
        None => (None, None, &mut [], 0, 0),
    };
    let frame = frame.as_ref();
    let cloud_starts = match frame {
        Some(f) => costed_starts(quarter.len() / qw.max(1), bands, |y| f.row_cost(y, qh)),
        None => [0; MAX_BANDS + 1],
    };
    let cloud_bands = split_bands(quarter, qw, &cloud_starts).map(RwLock::new);
    let pixel_bands = split_bands(&mut fb.pixels[..w * h], w, &starts);
    let depth_bands = split_bands(&mut depth[..w * h], w, &starts);
    let barrier = Barrier::new(bands);
    let drawn = std::sync::atomic::AtomicU64::new(0);
    let (pass, cloud_bands, cloud_starts, barrier) = (&pass, &cloud_bands, &cloud_starts, &barrier);
    let drawn_ref = &drawn;
    let work = move |b: usize, pixels: &mut [u32], depths: &mut [f32]| {
        if let (Some(field), Some(frame)) = (field, frame) {
            let mut band = cloud_bands[b].write().expect("cloud band lock");
            field.render_rows(&mut band, qw, cloud_starts[b], qh, frame);
        }
        barrier.wait();
        if b == 0 {
            drawn_ref.store(
                started.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        let guards: [_; MAX_BANDS] =
            std::array::from_fn(|k| cloud_bands[k].read().expect("cloud band lock"));
        let rows = CloudRows {
            bands: std::array::from_fn(|k| &**guards[k]),
            starts: *cloud_starts,
            width: qw,
            height: qh,
        };
        pass.band(pixels, depths, starts[b], showing.map(|s| (&rows, s)));
    };
    let mut slices = pixel_bands.into_iter().zip(depth_bands);
    let slices: [_; MAX_BANDS] = std::array::from_fn(|_| Mutex::new(slices.next()));
    // Every share takes a band, and meets the others at the barrier.
    pool.run(&|b| {
        let (pixels, depths) = take(&slices, b).unwrap_or_default();
        work(b, pixels, depths);
    });
    drawn.into_inner() as f32 / 1.0e6
}

fn ms(since: Instant) -> f32 {
    since.elapsed().as_secs_f32() * 1000.0
}

/// The cloud buffer's quarter rows, in the bands their threads drew them in.
struct CloudRows<'a> {
    bands: [&'a [[f32; 4]]; MAX_BANDS],
    starts: Starts,
    width: usize,
    /// Rows in the whole quarter buffer.
    height: usize,
}

impl<'a> CloudRows<'a> {
    fn whole(rows: &'a [[f32; 4]], width: usize, height: usize) -> Self {
        let drawn = rows.len() / width.max(1);
        let mut starts = [drawn; MAX_BANDS + 1];
        starts[0] = 0;
        Self {
            bands: std::array::from_fn(|b| if b == 0 { rows } else { &[] }),
            starts,
            width,
            height,
        }
    }

    /// Quarter row `q`; past the rows drawn, the last of them.
    fn row(&self, q: usize) -> &'a [[f32; 4]] {
        let q = q.min(self.starts[MAX_BANDS].saturating_sub(1));
        let band = (1..MAX_BANDS)
            .take_while(|&b| self.starts[b] <= q)
            .last()
            .unwrap_or(0);
        // The last band starting at or before the row: an empty band starts where the next does.
        let offset = (q - self.starts[band]) * self.width;
        &self.bands[band][offset..offset + self.width]
    }
}

/// What the sky's rows share in one frame.
struct SkyPass<'a> {
    width: usize,
    sky_rows: &'a [[f32; 3]],
    glow_rows: &'a [f32],
    glow_columns: &'a [f32],
    open: &'a [usize],
    glow: [f32; 3],
    /// The sun's disc on the buffer, centre and radius, if it is in view.
    disc: Option<(f32, f32, f32)>,
    disc_colour: [f32; 3],
    fog: f32,
    /// The Milky Way and the moon's halo, at night.
    stars: Option<Stars<'a>>,
}

/// The night's glow as the sky pass reads it.
struct Stars<'a> {
    glow: &'a SkyGlow<'a>,
    azimuth: &'a [u16],
    slant: &'a [f32],
    view: &'a View,
    /// Whether the band shows at all.
    milky: bool,
}

impl SkyPass<'_> {
    /// Fills the open pixels of `pixels` and `depths`, whole rows from `first_row`, under
    /// `clouds` and how much of them show.
    fn band(
        &self,
        pixels: &mut [u32],
        depths: &mut [f32],
        first_row: usize,
        clouds: Option<(&CloudRows, f32)>,
    ) {
        let w = self.width;
        let rows = pixels.len() / w.max(1);
        let (glow, disc, disc_colour) = (self.glow, self.disc, self.disc_colour);
        // Luma is linear in the glow: the row's own, and the glow's at full strength.
        let glow_luma = luma(glow);
        // Fog veils the clouds, and a nearly clear sky shows only some of them.
        let clear = (1.0 - self.fog.powf(0.6)) * clouds.map_or(1.0, |c| c.1);
        for offset in 0..rows {
            let y = first_row + offset;
            let row = self.sky_rows[y];
            let glow_row = self.glow_rows[y];
            let base = offset * w;
            let row_luma = luma(row);
            // The row's brightest is its colour with the whole glow: if even that is under
            // the knee, nothing on the row needs easing.
            let eases = row_luma + glow_luma * glow_row > SKY_KNEE;
            let cloud_row = clouds.map(|(c, _)| QuarterRow::new(|q| c.row(q), c.height, y));
            // The clouds along the row, sampled a chunk at a time as the open pixels reach it.
            let mut cloud = [[0.0f32, 0.0, 0.0, 1.0]; CLOUD_CHUNK];
            let rise = self
                .stars
                .as_ref()
                .map_or(0.0, |s| s.view.rise(y as f32 + 0.5));
            let (mut chunk_start, mut chunk_end) = (0, 0);
            for x in 0..w {
                if y >= self.open[x] {
                    continue;
                }
                let g = glow_row * self.glow_columns[x];
                // The low sun's glow, and a golden horizon, stay under the sky's ceiling.
                let k = if eases {
                    sky_ease(row_luma + glow_luma * g)
                } else {
                    1.0
                };
                let mut rgb = [
                    (row[0] + glow[0] * g) * k,
                    (row[1] + glow[1] * g) * k,
                    (row[2] + glow[2] * g) * k,
                ];
                if let Some(s) = &self.stars
                    && s.milky
                    && rise > 0.0
                {
                    let step = ((rise * s.slant[x] * heavens::TAN_STEPS) as usize)
                        .min(heavens::TAN_CELLS - 1);
                    // Dithered between cells, in sixteenths.
                    let (da, db) = (
                        usize::from(DITHER16[y & 3][x & 3]),
                        usize::from(DITHER16[(x + 1) & 3][(y + 2) & 3]),
                    );
                    let altitude = ((usize::from(s.glow.tan_cells[step]) + db) >> 4)
                        .min(heavens::ALT_CELLS - 1);
                    let mut azimuth = (usize::from(s.azimuth[x]) + da) >> 4;
                    if azimuth >= heavens::AZ_CELLS {
                        azimuth -= heavens::AZ_CELLS;
                    }
                    let cell = altitude * heavens::AZ_CELLS + azimuth;
                    let b = s.glow.table[cell];
                    let m = s.glow.milky;
                    rgb = [rgb[0] + m[0] * b, rgb[1] + m[1] * b, rgb[2] + m[2] * b];
                }
                let mut through = 1.0;
                if let Some(row) = &cloud_row {
                    // Fog veils the clouds as it does the sky behind them.
                    if x >= chunk_end {
                        chunk_start = x / CLOUD_CHUNK * CLOUD_CHUNK;
                        chunk_end = (chunk_start + CLOUD_CHUNK).min(w);
                        row.fill(chunk_start, &mut cloud[..chunk_end - chunk_start]);
                    }
                    let [cr, cg, cb, t] = cloud[x - chunk_start];
                    let t = 1.0 - (1.0 - t) * clear;
                    rgb = [
                        rgb[0] * t + cr * clear,
                        rgb[1] * t + cg * clear,
                        rgb[2] * t + cb * clear,
                    ];
                    // Clouds lit by a high sun stay under the sky's ceiling with it.
                    // Most cloud is under the knee: only what is over it pays for the easing.
                    let l = luma(rgb);
                    if l > SKY_KNEE {
                        let k = sky_ease(l);
                        rgb = rgb.map(|c| c * k);
                    }
                    through = t;
                }
                if let Some(((hx, hy), width, colour)) =
                    self.stars.as_ref().and_then(|s| s.glow.halo)
                {
                    let (dx, dy) = (x as f32 + 0.5 - hx, y as f32 + 0.5 - hy);
                    let reach = 4.0 * width;
                    if dx.abs() < reach && dy.abs() < reach {
                        let f = 1.0 / (1.0 + (dx * dx + dy * dy) / (width * width));
                        let f = f * f * (1.5 - 0.5 * through);
                        rgb = [
                            rgb[0] + colour[0] * f,
                            rgb[1] + colour[1] * f,
                            rgb[2] + colour[2] * f,
                        ];
                    }
                }
                if let Some((sx, sy, r)) = disc {
                    let (dx, dy) = (x as f32 + 0.5 - sx, y as f32 + 0.5 - sy);
                    let d2 = (dx * dx + dy * dy) / (r * r);
                    if d2 < 64.0 {
                        let halo = 0.35 * (-d2 / 10.0).exp();
                        let core = (1.5 - d2.sqrt()).clamp(0.0, 1.0);
                        rgb = mix(rgb, disc_colour, (core + halo).min(1.0) * through);
                    }
                }
                pixels[base + x] = dither_pixel(rgb, bayer_threshold(x, y));
                depths[base + x] = f32::INFINITY;
            }
        }
    }
}

/// What every column's march shares in one frame.
struct March<'a> {
    view: &'a View,
    light: &'a Light,
    ground: &'a Ground,
    table: Option<(&'a Skyline, &'a [f32])>,
    start: f32,
    h: usize,
}

impl March<'_> {
    /// Marches column `x` out from the eye, nearest first: each sample fills the rows it rises
    /// above everything nearer, through `put(row, pixel, depth)`, so nothing is drawn twice.
    /// Gives the lowest row left open, and the samples taken.
    fn column(&self, x: usize, mut put: impl FnMut(usize, u32, f32)) -> (usize, u32) {
        let (view, light, ground, h) = (self.view, self.light, self.ground, self.h);
        // Dark earth in the clearing, the bush beyond near-silhouette.
        let clearing = [64.0f32, 53.0, 44.0].map(|c| c / 128.0);
        let bush = [16.0f32, 20.0, 19.0].map(|c| c / 128.0);
        let emit = glass::emission(light.altitude);
        let u = view.across(x as f32 + 0.5);
        let dir = [
            view.forward[0] + view.right[0] * u,
            view.forward[2] + view.right[2] * u,
        ];
        let (bearing, stretch) = (dir[1].atan2(dir[0]), dir[0].hypot(dir[1]));
        // The lowest row still open: everything below it is drawn.
        let mut open = h as f32;
        // Kept within NEAR_GROUND of the eye across the ground, where `below` holds.
        let mut z = self.start.min(NEAR_GROUND / stretch).max(0.4);
        let mut step = 0u32;
        while z < FAR && open > 0.0 {
            step += 1;
            if let Some((skyline, table)) = self.table.filter(|_| step.is_multiple_of(8)) {
                // Further samples are further off, so the highest surface beyond here
                // shows no higher than it would here.
                let rise = (skyline.above(table, bearing, z * stretch) - view.eye[1]).max(0.0);
                if view.row_of(rise / z) >= open {
                    break;
                }
            }
            let (wx, wz) = (view.eye[0] + dir[0] * z, view.eye[2] + dir[1] * z);
            let height = ground.surface(wx, wz);
            let row = view.row_of((height - view.eye[1]) / z);
            if row < open {
                let (normal, b, tone) = ground.texel(wx, wz);
                let albedo = mix(clearing, bush, b).map(|c| c * (1.0 + 0.2 * tone));
                let lit = dot(normal, light.towards_sun).max(0.0);
                let mut shade: [f32; 3] = std::array::from_fn(|i| {
                    albedo[i]
                        * (light.ambient[i] * (0.75 + 0.25 * normal[1]) + light.direct[i] * lit)
                });
                // The pools of moss light, glowing with the dark. (The mycelium's cracks are
                // drawn over the land.)
                if b < 0.97 && z < MOSS_REACH {
                    let k = emit * (1.0 - b) * ground.glow_at(wx, wz);
                    for (i, c) in shade.iter_mut().enumerate() {
                        *c += k * MOSS[i];
                    }
                }
                let colour = haze(shade, light, z);
                let top = row.max(0.0).ceil() as usize;
                let bottom = (open as usize).min(h);
                if bottom >= top + 8 {
                    // The colour is the same all down the run and the dither repeats every 8
                    // rows: pack the 8 pixels once.
                    let packed: [u32; 8] =
                        std::array::from_fn(|k| dither_pixel(colour, bayer_threshold(x, k)));
                    for y in top..bottom {
                        put(y, packed[y & 7], z);
                    }
                } else {
                    for y in top..bottom {
                        put(y, dither_pixel(colour, bayer_threshold(x, y)), z);
                    }
                }
                open = row.max(0.0).ceil();
            }
            z = next_sample(z);
        }
        ((open as usize).min(h), step)
    }
}

/// The land on one thread; see `land_threaded`.
pub fn land(
    buffers: &mut Buffers,
    view: &View,
    light: &Light,
    ground: &Ground,
    skyline: Option<&Skyline>,
) -> u32 {
    land_threaded(buffers, view, light, ground, skyline, &Pool::new(1))
}

/// The land, marched out from the eye along each half-resolution column, nearest first. With
/// more than one share in the pool, each marches a run of columns into a column-major scratch
/// and the frame's row bands are then filled from it, a band a share: the same pixels either
/// way. Allocates nothing.
pub fn land_threaded(
    buffers: &mut Buffers,
    view: &View,
    light: &Light,
    ground: &Ground,
    skyline: Option<&Skyline>,
    pool: &Pool,
) -> u32 {
    let (w, h) = (buffers.fb.width, buffers.fb.height);
    let table = skyline.and_then(|s| Some((s, s.table(view.eye[0], view.eye[2])?.0)));
    // Nearer than `start` nothing within NEAR_GROUND of the eye can rise above the bottom row:
    // the march begins there rather than at the eye's feet.
    let below = view.eye[1] - ground.highest_within(view.eye[0], view.eye[2], NEAR_GROUND);
    let lowest = view.rise(h as f32);
    let start = if below > 0.0 && lowest < 0.0 {
        below / -lowest
    } else {
        0.0
    };
    let march = March {
        view,
        light,
        ground,
        table,
        start,
        h,
    };
    let threads = pool.shares().clamp(1, MAX_THREADS);
    if threads == 1 || w < threads {
        let mut samples = 0;
        let (pixels, depth) = (&mut buffers.fb.pixels, &mut buffers.depth);
        for x in 0..w {
            let (open, steps) = march.column(x, |y, pixel, z| {
                pixels[y * w + x] = pixel;
                depth[y * w + x] = z;
            });
            buffers.open[x] = open;
            samples += steps;
        }
        return samples;
    }
    // Columns: a contiguous run of them a share.
    let per = w.div_ceil(threads);
    let mut counts = [0u32; MAX_THREADS];
    {
        let mut runs = buffers
            .columns
            .chunks_mut(per * h)
            .zip(buffers.column_depth.chunks_mut(per * h))
            .zip(buffers.open.chunks_mut(per))
            .zip(counts.iter_mut());
        let runs: [_; MAX_THREADS] = std::array::from_fn(|_| Mutex::new(runs.next()));
        let march = &march;
        pool.run(&|k| {
            let Some((((pixels, depth), open), count)) = take(&runs, k) else {
                return;
            };
            for (i, open) in open.iter_mut().enumerate() {
                let column = i * h;
                let (o, steps) = march.column(k * per + i, |y, pixel, z| {
                    pixels[column + y] = pixel;
                    depth[column + y] = z;
                });
                *open = o;
                *count += steps;
            }
        });
    }
    // Rows: a band a share, copied from the columns in tiles that stay in the cache. Rows
    // above a column's open row are the sky's, and left alone.
    let band = h.div_ceil(threads);
    let (columns, column_depth, open) = (&buffers.columns, &buffers.column_depth, &buffers.open);
    let mut bands = buffers
        .fb
        .pixels
        .chunks_mut(band * w)
        .zip(buffers.depth.chunks_mut(band * w));
    let bands: [_; MAX_THREADS] = std::array::from_fn(|_| Mutex::new(bands.next()));
    pool.run(&|k| {
        let Some((pixels, depth)) = take(&bands, k) else {
            return;
        };
        let first = k * band;
        let rows = pixels.len() / w;
        for x0 in (0..w).step_by(32) {
            for r in 0..rows {
                let y = first + r;
                for x in x0..(x0 + 32).min(w) {
                    if y >= open[x] {
                        pixels[r * w + x] = columns[x * h + y];
                        depth[r * w + x] = column_depth[x * h + y];
                    }
                }
            }
        }
    });
    counts.iter().sum()
}

/// The half-resolution frame doubled into `canvas`, `width` x `height` ARGB8888 pixels, a
/// band of rows a share: the same bytes as `Fb::upscale_into`. Allocates nothing.
pub fn upscale(fb: &Fb, canvas: &mut [u8], width: usize, height: usize, pool: &Pool) {
    let row_bytes = width * 4;
    let canvas = &mut canvas[..row_bytes * height];
    let shares = pool.shares().clamp(1, MAX_THREADS);
    // Bands of whole half-resolution rows: an even number of canvas rows each.
    let band = height.div_ceil(2).div_ceil(shares) * 2;
    let mut bands = canvas.chunks_mut(band * row_bytes);
    let bands: [_; MAX_THREADS] = std::array::from_fn(|_| Mutex::new(bands.next()));
    pool.run(&|k| {
        if let Some(rows) = take(&bands, k) {
            upscale_rows(&fb.pixels, fb.width, rows, width, k * band);
        }
    });
}

/// Half-resolution rows a chunk of [`upscale_finishing`] at the least: two quarter-resolution
/// rows, so a chunk holds whole blocks of the bloom's gather.
const FINISH_ROWS: usize = 8;
/// The most chunks [`upscale_finishing`] deals out.
const MOST_FINISH: usize = 192;

/// What [`upscale_finishing`] runs on each chunk before doubling it: its first half-resolution
/// row, its rows, and its share of the two quarter-resolution buffers.
pub type Finish<'a, A, B> = dyn Fn(usize, &mut [u32], (&mut [A], &mut [B])) + Sync + 'a;

/// As [`upscale`], but in chunks of whole half-resolution rows dealt round-robin, each first
/// finished by `finish` (the fog laid on, the glow gathered) while it is at hand, then
/// doubled. `quarter` are two buffers of quarter-resolution rows `quarter_width` wide, handed
/// out alongside: a chunk of half-resolution rows gets the quarter-resolution rows they fall
/// in. Either may be empty.
pub fn upscale_finishing<A: Send, B: Send>(
    (fb, canvas): (&mut Fb, &mut [u8]),
    (width, height): (usize, usize),
    pool: &Pool,
    (a, b, quarter_width): (&mut [A], &mut [B], usize),
    finish: &Finish<'_, A, B>,
) {
    let (fw, fh) = (fb.width, fb.height);
    if fw == 0 || fh == 0 {
        return;
    }
    let row_bytes = width * 4;
    let rows = FINISH_ROWS * fh.div_ceil(FINISH_ROWS * MOST_FINISH).max(1);
    let quarter = rows / FINISH_ROWS * 2 * quarter_width.max(1);
    let mut canvas = canvas[..row_bytes * height].chunks_mut(2 * rows * row_bytes);
    let mut pixels = fb.pixels[..fw * fh].chunks_mut(rows * fw);
    let mut a = a.chunks_mut(quarter);
    let mut b = b.chunks_mut(quarter);
    let slots: [_; MOST_FINISH] = std::array::from_fn(|_| {
        Mutex::new(
            pixels
                .next()
                .zip(canvas.next())
                .map(|(p, c)| (p, c, a.next(), b.next())),
        )
    });
    let shares = pool.shares().clamp(1, MAX_THREADS);
    pool.run(&|k| {
        for c in (k..MOST_FINISH).step_by(shares) {
            if let Some((pixels, canvas, a, b)) = take(&slots, c) {
                finish(
                    c * rows,
                    pixels,
                    (a.unwrap_or_default(), b.unwrap_or_default()),
                );
                upscale_rows(pixels, fw, canvas, width, 0);
            }
        }
    });
}

/// Share `k`'s part of a job, handed over once: nothing if there is no such share.
pub(super) fn take<T>(slots: &[Mutex<Option<T>>], k: usize) -> Option<T> {
    slots
        .get(k)?
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .take()
}

/// Up to this many corners after clipping a face at the near plane.
pub(super) const MAX_CORNERS: usize = 8;

/// A face's corners in the camera's frame, clipped to in front of the near plane.
pub(super) fn clip_near(corners: &[[f32; 3]; 4]) -> ([[f32; 3]; MAX_CORNERS], usize) {
    let mut out = [[0.0; 3]; MAX_CORNERS];
    let mut n = 0;
    for k in 0..4 {
        let (a, b) = (corners[k], corners[(k + 1) % 4]);
        let (ina, inb) = (a[2] >= NEAR, b[2] >= NEAR);
        if ina {
            out[n] = a;
            n += 1;
        }
        if ina != inb {
            let t = (NEAR - a[2]) / (b[2] - a[2]);
            out[n] = std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t);
            n += 1;
        }
    }
    (out, n)
}

/// A stone's face square on to `normal`, before the haze.
fn stone_lit(stone: &Stone, normal: [f32; 3], light: &Light) -> [f32; 3] {
    let grey = [1.05f32, 1.02, 0.96];
    let moss = [0.62f32, 0.8, 0.46];
    // Moss settles on what faces the sky.
    let mossy = (stone.moss * (0.55 + 0.6 * normal[1].max(0.0))).min(1.0);
    let albedo = mix(grey, moss, mossy).map(|c| c * (1.0 + stone.tone));
    let lit = dot(normal, light.towards_sun).max(0.0);
    std::array::from_fn(|i| {
        albedo[i] * (light.ambient[i] * (0.8 + 0.2 * normal[1].max(0.0)) + light.direct[i] * lit)
    })
}

/// A stone face's outward normal, and whether the eye sees its front.
fn face_normal(stone: &Stone, face: usize, eye: [f32; 3]) -> ([f32; 3], bool) {
    let (n, mid) = (stone.normals[face], stone.mids[face]);
    let to_eye = [eye[0] - mid[0], eye[1] - mid[1], eye[2] - mid[2]];
    (n, dot(n, to_eye) > 0.0)
}

/// Whether any of a stone could be in front of the eye.
fn ahead(view: &View, stone: &Stone) -> bool {
    view.camera(stone.centre)[2] > NEAR - stone.reach
}

/// What a block of the glass ruin gives of its own on a face square on to `normal`: a dim
/// smoky reflection of the light, and moss light glowing on what faces the sky, at night.
fn ruin_glow(stone: &Stone, normal: [f32; 3], light: &Light, distance: f32) -> [f32; 3] {
    let lit = stone_lit(stone, normal, light).map(|c| c * RUIN_REFLECT);
    let emit = glass::emission(light.altitude);
    let up = normal[1].max(0.0);
    let moss = emit * stone.moss * up * up;
    let own = std::array::from_fn(|i| lit[i] + RUIN_MOSS[i] * moss);
    haze(own, light, distance)
}

/// Fills a convex face of smoky glass: what is behind shows through it, darkened and tinted,
/// with the face's own light over it; depth tested and written like `fill`.
fn fill_glass(
    buffers: &mut Buffers,
    (w, h): (usize, usize),
    poly: &[(f32, f32, f32)],
    own: [f32; 3],
) {
    let top = poly.iter().map(|p| p.1).fold(f32::MAX, f32::min);
    let bottom = poly.iter().map(|p| p.1).fold(f32::MIN, f32::max);
    let (y0, y1) = (
        (top - 0.5).ceil().max(0.0) as usize,
        ((bottom - 0.5).floor() + 1.0).clamp(0.0, h as f32) as usize,
    );
    for y in y0..y1 {
        let cy = y as f32 + 0.5;
        let (mut left, mut right) = (f32::MAX, f32::MIN);
        let (mut inv_left, mut inv_right) = (0.0, 0.0);
        for k in 0..poly.len() {
            let (a, b) = (poly[k], poly[(k + 1) % poly.len()]);
            if (a.1 <= cy) == (b.1 <= cy) {
                continue;
            }
            let t = (cy - a.1) / (b.1 - a.1);
            let x = a.0 + (b.0 - a.0) * t;
            let inv = a.2 + (b.2 - a.2) * t;
            if x < left {
                left = x;
                inv_left = inv;
            }
            if x > right {
                right = x;
                inv_right = inv;
            }
        }
        if left > right {
            continue;
        }
        let (x0, x1) = (
            (left - 0.5).ceil().max(0.0) as usize,
            ((right - 0.5).floor() + 1.0).clamp(0.0, w as f32) as usize,
        );
        let span = (right - left).max(1e-6);
        for x in x0..x1 {
            let t = (x as f32 + 0.5 - left) / span;
            let depth = 1.0 / (inv_left + (inv_right - inv_left) * t).max(1e-6);
            let i = y * w + x;
            if depth < buffers.depth[i] {
                buffers.depth[i] = depth;
                let p = buffers.fb.pixels[i];
                let was = [(p >> 16) & 0xff, (p >> 8) & 0xff, p & 0xff].map(|v| v as f32);
                let c = std::array::from_fn(|k| was[k] * RUIN_TINT[k] + own[k]);
                buffers.fb.pixels[i] = dither_pixel(c, bayer_threshold(x, y));
            }
        }
    }
}

/// The wall's stones: each face the eye sees, filled at half resolution with its depth tested
/// against the land and the other stones.
pub fn stones(buffers: &mut Buffers, view: &View, light: &Light, stones: &[Stone]) {
    let (w, h) = (buffers.fb.width, buffers.fb.height);
    for stone in stones {
        if !ahead(view, stone) {
            continue;
        }
        for (f, face) in Stone::FACES.iter().enumerate() {
            let (normal, front) = face_normal(stone, f, view.eye);
            if !front {
                continue;
            }
            let corners = face.map(|k| view.camera(stone.corners[k]));
            if corners.iter().all(|c| c[2] < NEAR) {
                continue;
            }
            let (clipped, n) = clip_near(&corners);
            if n < 3 {
                continue;
            }
            let mut screen = [(0.0f32, 0.0f32, 0.0f32); MAX_CORNERS];
            for k in 0..n {
                let (sx, sy) = view.screen(clipped[k]);
                screen[k] = (sx, sy, 1.0 / clipped[k][2]);
            }
            let distance = clipped[..n].iter().map(|c| c[2]).fold(f32::MAX, f32::min);
            let own = ruin_glow(stone, normal, light, distance);
            fill_glass(buffers, (w, h), &screen[..n], own);
        }
    }
}

/// Fills a convex polygon given by its half-resolution corners (column, row, 1/depth), testing
/// and writing depth. 1/depth is affine across the screen for a flat face.
pub(super) fn fill(
    buffers: &mut Buffers,
    w: usize,
    h: usize,
    poly: &[(f32, f32, f32)],
    colour: [f32; 3],
) {
    let top = poly.iter().map(|p| p.1).fold(f32::MAX, f32::min);
    let bottom = poly.iter().map(|p| p.1).fold(f32::MIN, f32::max);
    let (y0, y1) = (
        (top - 0.5).ceil().max(0.0) as usize,
        ((bottom - 0.5).floor() + 1.0).clamp(0.0, h as f32) as usize,
    );
    for y in y0..y1 {
        let cy = y as f32 + 0.5;
        let (mut left, mut right) = (f32::MAX, f32::MIN);
        let (mut inv_left, mut inv_right) = (0.0, 0.0);
        for k in 0..poly.len() {
            let (a, b) = (poly[k], poly[(k + 1) % poly.len()]);
            if (a.1 <= cy) == (b.1 <= cy) {
                continue;
            }
            let t = (cy - a.1) / (b.1 - a.1);
            let x = a.0 + (b.0 - a.0) * t;
            let inv = a.2 + (b.2 - a.2) * t;
            if x < left {
                left = x;
                inv_left = inv;
            }
            if x > right {
                right = x;
                inv_right = inv;
            }
        }
        if left > right {
            continue;
        }
        let (x0, x1) = (
            (left - 0.5).ceil().max(0.0) as usize,
            ((right - 0.5).floor() + 1.0).clamp(0.0, w as f32) as usize,
        );
        let span = (right - left).max(1e-6);
        for x in x0..x1 {
            let t = (x as f32 + 0.5 - left) / span;
            let depth = 1.0 / (inv_left + (inv_right - inv_left) * t).max(1e-6);
            let i = y * w + x;
            if depth < buffers.depth[i] {
                buffers.depth[i] = depth;
                buffers.fb.pixels[i] = dither_pixel(colour, bayer_threshold(x, y));
            }
        }
    }
}

/// Lines on the full-resolution canvas: the wall stones' outlines and the ash's limbs, hidden
/// where something stands nearer.
#[allow(clippy::too_many_arguments)]
pub fn lines(
    canvas: &mut [u8],
    (width, height): (usize, usize),
    buffers: &Buffers,
    view: &View,
    light: &Light,
    things: (&Wall, &[Segment]),
    pool: &Pool,
) {
    banded(canvas, (width, height), pool, &|band| {
        lines_in(band, buffers, view, light, things);
    });
}

/// An anti-aliased line that adds its light to what it crosses, under the line ceiling: a
/// glowing thread never darkens the ground it lies on, by day or by night.
pub(super) fn glow_line(
    band: &mut Band,
    a: End,
    b: End,
    visible: &impl Fn(usize, usize, f32) -> bool,
) {
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as usize;
    let steep = dy.abs() > dx.abs();
    let (top, bottom) = (band.first_row as f32, (band.first_row + band.rows) as f32);
    if a.y.max(b.y) < top - 2.0 || a.y.min(b.y) > bottom + 1.0 {
        return;
    }
    let width = band.width;
    for k in 0..=steps {
        let t = k as f32 / steps as f32;
        let (x, y) = (a.x + dx * t, a.y + dy * t);
        let depth = a.depth + (b.depth - a.depth) * t;
        let colour: [f32; 3] =
            std::array::from_fn(|i| a.colour[i] + (b.colour[i] - a.colour[i]) * t);
        // The two pixels across the line, by how near each is; the ends at half strength so
        // joined pieces do not double up.
        let end = if k == 0 || k == steps { 0.5 } else { 1.0 };
        let m = if steep { x - 0.5 } else { y - 0.5 };
        let (minor, frac) = (m.floor(), m - m.floor());
        for (offset, weight) in [(0.0, 1.0 - frac), (1.0, frac)] {
            let (px, py) = if steep {
                (minor + offset, y.floor())
            } else {
                (x.floor(), minor + offset)
            };
            if px < 0.0 || px >= width as f32 || py < top || py >= bottom {
                continue;
            }
            let (px, py) = (px as usize, py as usize);
            if !visible(px, py, depth) {
                continue;
            }
            let i = ((py - band.first_row) * width + px) * 4;
            let p = &mut band.pixels[i..i + 4];
            let was = [f32::from(p[2]), f32::from(p[1]), f32::from(p[0])];
            let w = weight * end;
            let sum: [f32; 3] = std::array::from_fn(|c| was[c] + colour[c] * w);
            let out = if luma(sum) > LINE_CEILING {
                cap_luma(sum, LINE_CEILING.max(luma(was)))
            } else {
                sum
            };
            p[2] = out[0].round().clamp(0.0, 255.0) as u8;
            p[1] = out[1].round().clamp(0.0, 255.0) as u8;
            p[0] = out[2].round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// The most canvas chunks [`dealt`] hands out.
const MOST_DEALT: usize = 96;

/// As [`banded`], but in chunks of a few dozen canvas rows dealt round-robin to the shares, so
/// that lines crowded low in the frame (on the ground, near the eye) are shared out evenly.
pub(super) fn dealt(
    canvas: &mut [u8],
    (width, height): (usize, usize),
    pool: &Pool,
    draw: &(dyn Fn(&mut Band) + Sync),
) {
    let shares = pool.shares().clamp(1, MAX_THREADS);
    let rows = 24.max(height.div_ceil(MOST_DEALT));
    let mut bands = canvas[..width * height * 4]
        .chunks_mut(rows * width * 4)
        .enumerate()
        .map(|(k, pixels)| Band {
            rows: pixels.len() / (width * 4),
            pixels,
            width,
            first_row: k * rows,
        });
    let bands: [_; MOST_DEALT] = std::array::from_fn(|_| Mutex::new(bands.next()));
    pool.run(&|k| {
        for c in (k..MOST_DEALT).step_by(shares) {
            if let Some(mut band) = take(&bands, c) {
                draw(&mut band);
            }
        }
    });
}

/// Runs `draw` over bands of canvas rows, a share each: every share draws every line, clipped
/// to its rows, so the pixels are the same however many share the work.
pub(super) fn banded(
    canvas: &mut [u8],
    (width, height): (usize, usize),
    pool: &Pool,
    draw: &(dyn Fn(&mut Band) + Sync),
) {
    let shares = pool.shares().clamp(1, MAX_THREADS);
    let rows = height.div_ceil(shares);
    let mut bands = canvas[..width * height * 4]
        .chunks_mut(rows * width * 4)
        .enumerate()
        .map(|(k, pixels)| Band {
            rows: pixels.len() / (width * 4),
            pixels,
            width,
            first_row: k * rows,
        });
    let bands: [_; MAX_THREADS] = std::array::from_fn(|_| Mutex::new(bands.next()));
    pool.run(&|k| {
        if let Some(mut band) = take(&bands, k) {
            draw(&mut band);
        }
    });
}

/// The lines that cross `band`.
fn lines_in(
    band: &mut Band,
    buffers: &Buffers,
    view: &View,
    light: &Light,
    (wall, segments): (&Wall, &[Segment]),
) {
    let (hw, depth) = (buffers.fb.width, &buffers.depth);
    let visible = |x: usize, y: usize, d: f32| {
        let i = (y / 2) * hw + x / 2;
        d <= depth.get(i).copied().unwrap_or(f32::INFINITY) * 1.03 + 0.06
    };
    let end = |c: [f32; 3], colour: [f32; 3]| {
        let (x, y) = view.screen(c);
        End {
            x: x * 2.0,
            y: y * 2.0,
            depth: c[2],
            colour,
        }
    };
    let draw = |band: &mut Band, a: [f32; 3], b: [f32; 3], colour_at: &dyn Fn(f32) -> [f32; 3]| {
        let (mut a, mut b) = (a, b);
        if a[2] < NEAR && b[2] < NEAR {
            return;
        }
        // Clip at the near plane.
        if a[2] < NEAR || b[2] < NEAR {
            let t = (NEAR - a[2]) / (b[2] - a[2]);
            let cut: [f32; 3] = std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t);
            if a[2] < NEAR {
                a = cut;
            } else {
                b = cut;
            }
        }
        line(
            band,
            end(a, cap_luma(colour_at(a[2]), LINE_CEILING)),
            end(b, cap_luma(colour_at(b[2]), LINE_CEILING)),
            &visible,
        );
    };
    let fade = |colour: [f32; 3], range: f32| {
        move |z: f32| {
            let near = (1.0 - z / range).clamp(0.0, 1.0);
            mix(
                haze(colour, light, z),
                light.haze_colour,
                1.0 - near * near.sqrt(),
            )
        }
    };
    // Stones are outlined where they turn away from the eye, round their tops and at their
    // feet, never across their facets: a little lighter than the face beside the line, and
    // mossy green-grey along the top, so they read as weathered stone and not as crates.
    const R: usize = Stone::RING;
    let emit = glass::emission(light.altitude);
    for stone in &wall.stones {
        if !ahead(view, stone) {
            continue;
        }
        let mut front = [false; Stone::FACES.len()];
        let mut normals = [[0.0f32; 3]; Stone::FACES.len()];
        for f in 0..Stone::FACES.len() {
            (normals[f], front[f]) = face_normal(stone, f, view.eye);
        }
        let c = &stone.corners;
        let mut edge = |a: usize, b: usize, face: usize, rim: bool| {
            // The glass's own edge catching the light, and the glow in its cracks: amber at
            // the sides, moss green along the top.
            let lit = stone_lit(stone, normals[face], light).map(|x| x * RUIN_REFLECT * 1.6);
            let glow = if rim { RUIN_TOP } else { RUIN_CRACK };
            let k = emit * (0.45 + 0.35 * stone.moss);
            let colour: [f32; 3] = std::array::from_fn(|i| lit[i] + glow[i] * k);
            let at = fade(colour, 140.0);
            draw(band, view.camera(c[a]), view.camera(c[b]), &at);
        };
        for k in 0..R {
            let (n, p) = ((k + 1) % R, (k + R - 1) % R);
            let (lower, upper, top) = (k, R + k, Stone::top_face_of_edge(k));
            if front[lower] {
                edge(k, n, lower, false);
            }
            // The upright edges between sides, and the shoulder between the rings, only
            // where they are the stone's outline.
            if front[lower] != front[p] {
                edge(k, R + k, if front[lower] { lower } else { p }, false);
            }
            if front[upper] != front[R + p] {
                edge(
                    R + k,
                    2 * R + k,
                    if front[upper] { upper } else { R + p },
                    false,
                );
            }
            if front[lower] != front[upper] {
                edge(
                    R + k,
                    R + n,
                    if front[lower] { lower } else { upper },
                    false,
                );
            }
            if front[upper] || front[top] {
                edge(2 * R + k, 2 * R + n, top, true);
            }
        }
    }
    // Foliage keeps its colour through the haze, and thins out over the last of its range.
    for segment in segments {
        let at = |z: f32| {
            let out = ((segment.range - z) / (0.25 * segment.range)).clamp(0.0, 1.0);
            mix(light.haze_colour, haze(segment.colour, light, z), out)
                .map(|c| c * (0.4 + 0.6 * out))
        };
        draw(band, view.camera(segment.a), view.camera(segment.b), &at);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_finishing_upscale_finishes_each_row_once_then_doubles_it() {
        for (width, height) in [(641usize, 361usize), (64, 2), (1920, 1080)] {
            let (fw, fh) = (width.div_ceil(2), height.div_ceil(2));
            let mut fb = Fb {
                width: fw,
                height: fh,
                pixels: vec![0; fw * fh],
            };
            for (i, p) in fb.pixels.iter_mut().enumerate() {
                *p = 0xff00_0000 | (i as u32).wrapping_mul(2_654_435_761) >> 8;
            }
            let qw = fw.div_ceil(4);
            let copy = |fb: &Fb| Fb {
                width: fb.width,
                height: fb.height,
                pixels: fb.pixels.clone(),
            };
            let mut counts = vec![0u32; qw * fh.div_ceil(4)];
            let mut opens = vec![0u8; counts.len()];
            for shares in [1, 3, 4] {
                let mut done = copy(&fb);
                done.pixels.iter_mut().for_each(|p| *p ^= 0x0000_ff00);
                let mut want = vec![0u8; width * height * 4];
                upscale(&done, &mut want, width, height, &Pool::new(1));
                let mut work = copy(&fb);
                let mut got = vec![0u8; width * height * 4];
                counts.fill(0);
                upscale_finishing(
                    (&mut work, &mut got),
                    (width, height),
                    &Pool::new(shares),
                    (&mut counts, &mut opens, qw),
                    &|first, rows, (counts, _)| {
                        assert_eq!(first % 8, 0);
                        for (r, row) in rows.chunks_mut(fw).enumerate() {
                            row.iter_mut().for_each(|p| *p ^= 0x0000_ff00);
                            // Each row finds its own quarter-resolution row in the chunk.
                            counts[r / 4 * qw] += 1;
                        }
                    },
                );
                assert!(got == want, "{width}x{height} on {shares}");
                for (q, row) in counts.chunks(qw).enumerate() {
                    assert_eq!(row[0] as usize, (fh - 4 * q).min(4), "quarter row {q}");
                }
            }
        }
    }

    #[test]
    fn the_sky_eases_off_smoothly_under_its_ceiling() {
        let luma = |c: [f32; 3]| (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) / 255.0;
        // Dim sky is untouched.
        assert_eq!(soften_sky([40.0, 50.0, 70.0]), [40.0, 50.0, 70.0]);
        // Brighter keeps getting brighter, but never reaches the ceiling.
        let mut last = 0.0;
        for k in 0..=60 {
            let v = 40.0 + k as f32 * 3.6;
            let y = luma(soften_sky([v, v * 0.85, v * 0.6]));
            assert!(y >= last && y < SKY_CEILING, "{v}: {y}");
            last = y;
        }
        assert!(last > SKY_CEILING - 0.02, "{last}");
    }

    #[test]
    fn a_low_sun_glows_no_brighter_than_the_sky_ceiling_and_its_core() {
        use super::super::{camera::Pose, sky::light};
        use crate::skyfall::palette::luma_stats;
        // An open horizon, looking at the sun: nothing in the way of its glow.
        for altitude in [0.5f32, 3.0, 7.0, 15.0, 40.0] {
            let light = light(altitude, 290.0);
            let pose = Pose {
                x: 0.0,
                y: 0.0,
                z: 0.0,
                yaw: 290f32.to_radians(),
                pitch: 0.0,
            };
            let mut buffers = Buffers::new();
            // At the sheets' size, so the 99.99th percentile means what it does there: the
            // sun's core is under its 0.01 %, the sky's wash is not.
            buffers.fit(1920, 1080);
            let view = View::new(&pose, buffers.fb.width, buffers.fb.height);
            sky(&mut buffers, &view, &light, None, None, &Pool::new(1));
            let mut canvas = vec![0u8; 1920 * 1080 * 4];
            buffers.fb.upscale_into(&mut canvas, 1920, 1080, 1);
            let stats = luma_stats(&canvas);
            let (peak, max) = (stats.peak as f32, stats.max as f32);
            // The dither may round a pixel up a step.
            assert!(
                peak <= SKY_CEILING + 0.01,
                "sun at {altitude}: the sky's peak luma {peak} is over its ceiling"
            );
            assert!(
                max <= DISC_CEILING.min(light.peak) + 0.015,
                "sun at {altitude}: max luma {max} over the disc's ceiling"
            );
        }
    }

    #[test]
    fn fog_swallows_the_far_ash_first_and_clear_air_is_as_before() {
        use super::super::sky::{CLEAR_HAZE, light};
        let clear = light(30.0, 0.0);
        // Clear air hazes toward the horizon as it always has.
        assert_eq!(clear.fogged(0.0), clear);
        assert_eq!(clear.haze_colour, clear.horizon);
        assert_eq!(clear.haze, CLEAR_HAZE);
        let bark = [60.0, 50.0, 40.0];
        let gone = |light: &Light, d: f32| {
            let c = haze(bark, light, d);
            let all = light.haze_colour;
            // How far bark at `d` has gone toward the fog's colour.
            (c[0] - bark[0]) / (all[0] - bark[0])
        };
        let (mist, thick) = (clear.fogged(0.3), clear.fogged(0.95));
        // Near things stay; far ash goes, and further in thick fog than in mist.
        assert!(gone(&thick, 3.0) < 0.2, "{}", gone(&thick, 3.0));
        assert!(gone(&thick, 120.0) > 0.95, "{}", gone(&thick, 120.0));
        assert!(gone(&mist, 120.0) < gone(&thick, 120.0));
        assert!(gone(&mist, 120.0) > gone(&clear, 120.0) + 0.1);
        // Thick fog at golden hour fills the frame, so it is dim however bright the sky.
        let golden = light(4.0, 290.0).fogged(0.95);
        for c in [golden.haze_colour, golden.horizon, golden.zenith] {
            assert!(
                luma(c) <= 0.245,
                "fog at golden hour {c:?}: luma {}",
                luma(c)
            );
        }
        // Mist and fog veil the sky's glow too.
        assert!(thick.glow.iter().sum::<f32>() < clear.glow.iter().sum::<f32>() * 0.2);
    }

    #[test]
    fn clouds_under_a_high_sun_stay_under_the_sky_ceiling() {
        use super::super::{camera::Pose, clouds::Sky, sky::light};
        use crate::skyfall::palette::luma_stats;
        for (altitude, azimuth, oktas) in [
            (75.0f32, 10.0f32, 8.0f32),
            (60.0, 300.0, 4.0),
            (8.0, 290.0, 6.0),
        ] {
            let light = light(altitude, azimuth);
            let pose = Pose {
                x: 0.0,
                y: 0.0,
                z: 0.0,
                yaw: azimuth.to_radians(),
                pitch: 0.45,
            };
            let mut buffers = Buffers::new();
            buffers.fit(1920, 1080);
            let (w, h) = (buffers.fb.width, buffers.fb.height);
            let view = View::new(&pose, w, h);
            let mut clouds = Sky::new(2);
            clouds.set(oktas, &light);
            let work = clouds.work(&view, &light, 30.0, (w, h), h);
            sky(&mut buffers, &view, &light, Some(work), None, &Pool::new(1));
            let mut canvas = vec![0u8; 1920 * 1080 * 4];
            buffers.fb.upscale_into(&mut canvas, 1920, 1080, 1);
            let peak = luma_stats(&canvas).peak as f32;
            assert!(
                peak <= SKY_CEILING + 0.01,
                "sun at {altitude}, {oktas} oktas: peak luma {peak}"
            );
        }
    }

    #[test]
    fn clouds_veil_the_sky_and_only_its_rows_are_drawn() {
        use super::super::{camera::Pose, clouds::Sky, sky::light};
        let light = light(25.0, 300.0);
        let pose = Pose {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            yaw: 300f32.to_radians(),
            pitch: 0.2,
        };
        let mut buffers = Buffers::new();
        buffers.fit(640, 360);
        let (w, h) = (buffers.fb.width, buffers.fb.height);
        let view = View::new(&pose, w, h);
        let mut clouds = Sky::new(5);
        // Sky down to row 60 only: the clouds draw quarter rows to 31 and leave the rest.
        clouds.draw(&view, &light, 40.0, (w, h), 60);
        let (qw, qh) = clouds.size();
        assert_eq!((qw, qh), (w / 2, h / 2));
        let untouched = |q: usize| clouds.row(q).iter().all(|&p| p == [0.0, 0.0, 0.0, 1.0]);
        assert!((32..qh).all(untouched), "clouds drawn below the sky");
        let veiled = (0..30)
            .flat_map(|q| clouds.row(q).iter())
            .filter(|p| p[3] < 0.9)
            .count();
        assert!(veiled > qw * 2, "only {veiled} quarter pixels clouded");
        // The sky they veil differs from a clear one.
        let mut clear = Buffers::new();
        clear.fit(640, 360);
        sky(&mut clear, &view, &light, None, None, &Pool::new(1));
        let work = clouds.work(&view, &light, 40.0, (w, h), 60);
        sky(&mut buffers, &view, &light, Some(work), None, &Pool::new(1));
        let differs = (0..w * 50)
            .filter(|&i| clear.fb.pixels[i] != buffers.fb.pixels[i])
            .count();
        assert!(differs > w * 5, "clouds changed {differs} sky pixels");
    }

    #[test]
    fn a_raised_view_turns_truly_on_its_middle_and_keeps_its_columns_upright() {
        use super::super::camera::Pose;
        let pose = |pitch: f32| Pose {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            yaw: 0.4,
            pitch,
        };
        let (w, h) = (960usize, 540usize);
        // Level, it is the plain pinhole.
        let level = View::new(&pose(0.0), w, h);
        let c = [3.0, 2.0, 10.0];
        let (x, y) = level.screen(c);
        assert!((x - (level.centre_x + level.focal * 0.3)).abs() < 1e-3);
        assert!((y - (level.horizon - level.focal * 0.2)).abs() < 1e-3);
        for pitch in [-0.3f32, 0.2, 0.7, 1.0] {
            let view = View::new(&pose(pitch), w, h);
            // Rows and rises are each other's inverse.
            for row in [0.0f32, 100.0, 270.0, 539.0] {
                assert!(
                    (view.row_of(view.rise(row)) - row).abs() < 1e-2,
                    "{pitch} {row}"
                );
            }
            // The middle of the frame is the pitch's direction, and up the middle column the
            // angle grows as a true turn: a tenth of a radian above the middle is pitch + 0.1
            // up.
            let middle = view.rise(view.centre_y).atan();
            assert!((middle - pitch).abs() < 1e-4, "{pitch}: {middle}");
            let above = view.rise(view.centre_y - view.focal * 0.1f32.tan()).atan();
            assert!((above - pitch - 0.1).abs() < 1e-4, "{pitch}: {above}");
            // A column's bearing is the one the screen put there.
            let (sx, _) = view.screen([4.0, 1.0, 10.0]);
            assert!((view.across(sx) - 0.4).abs() < 1e-4, "{pitch}");
            // A vertical line stays one column.
            let (a, _) = view.screen([2.0, -5.0, 10.0]);
            let (b, _) = view.screen([2.0, 30.0, 10.0]);
            assert!((a - b).abs() < 1e-3);
            // Across the middle, as many pixels a radian as up it.
            let tiny = 1e-3f32;
            let (sx, _) = view.screen([tiny, pitch.tan(), 1.0]);
            let across = (sx - view.centre_x) / (tiny * pitch.cos());
            assert!(
                (across / view.focal - 1.0).abs() < 1e-2,
                "{pitch}: {across}"
            );
        }
        // It never tilts past the zenith.
        let steep = View::new(&pose(1.5), w, h);
        assert!(steep.rise(0.0).is_finite() && steep.rise(0.0) > 0.0);
        assert!(steep.pitch <= MOST_PITCH);
    }

    #[test]
    fn the_milky_way_and_the_moons_halo_glow_faintly_in_the_night_sky() {
        use super::super::{camera::Pose, heavens::Heavens, sky::light};
        use crate::celestial::time::unix_from_civil;
        use crate::skyfall::palette::luma;
        // 2026-10-10 21:30 AEDT, moonless: the band runs low through the south-south-west.
        let mut heavens = Heavens::new(-37.8748, 145.3497, true);
        heavens.update(unix_from_civil(2026, 10, 10, 10, 30, 0.0), -22.9, 0.0);
        let light = light(-22.9, 250.0);
        let pose = Pose {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            yaw: 200f32.to_radians(),
            pitch: 0.1,
        };
        let frame = |glow: bool| {
            let mut buffers = Buffers::new();
            buffers.fit(640, 360);
            let (w, h) = (buffers.fb.width, buffers.fb.height);
            let view = View::new(&pose, w, h);
            let stars = glow.then(|| heavens.glow(&view, 0.0)).flatten();
            assert_eq!(stars.is_some(), glow);
            sky(&mut buffers, &view, &light, None, stars, &Pool::new(2));
            buffers.fb.pixels.clone()
        };
        let (dark, banded) = (frame(false), frame(true));
        let unpack = |p: u32| {
            [
                (p >> 16 & 255) as f32,
                (p >> 8 & 255) as f32,
                (p & 255) as f32,
            ]
        };
        let lifted: Vec<f32> = dark
            .iter()
            .zip(&banded)
            .map(|(&a, &b)| luma(unpack(b)) - luma(unpack(a)))
            .collect();
        let brighter = lifted.iter().filter(|&&d| d > 0.01).count();
        assert!(
            brighter > lifted.len() / 20,
            "the band lifted {brighter} pixels"
        );
        // Faint: a few levels at most, under the night's own sky.
        let most = lifted.iter().copied().fold(0.0f32, f32::max);
        assert!(most < 0.06, "the band lifted a pixel by {most}");
        // By day there is none.
        let mut day = Heavens::new(-37.8748, 145.3497, true);
        day.update(unix_from_civil(2026, 10, 10, 2, 0, 0.0), 50.0, 0.0);
        let view = View::new(&pose, 320, 180);
        assert!(day.glow(&view, 0.0).is_none());
    }

    #[test]
    fn the_sky_is_the_same_on_any_number_of_threads() {
        use super::super::{camera::Pose, clouds::Sky, sky::light};
        // Golden hour into the sun, over a ragged skyline, so the bands are uneven.
        let light = light(4.0, 290.0);
        let pose = Pose {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            yaw: 290f32.to_radians(),
            pitch: 0.05,
        };
        let frame = |threads: usize, cloudy: bool| {
            let mut buffers = Buffers::new();
            buffers.fit(640, 360);
            let (w, h) = (buffers.fb.width, buffers.fb.height);
            for (x, open) in buffers.open.iter_mut().enumerate() {
                *open = (h / 3 + (x * 37 % 90)).min(h);
            }
            buffers.fb.pixels.fill(7);
            let view = View::new(&pose, w, h);
            let mut clouds = Sky::new(5);
            clouds.set(5.0, &light);
            let sky_rows = buffers.sky_extent();
            let work = cloudy.then(|| clouds.work(&view, &light, 40.0, (w, h), sky_rows));
            sky(&mut buffers, &view, &light, work, None, &Pool::new(threads));
            (buffers.fb.pixels.clone(), buffers.depth.clone())
        };
        let one = frame(1, false);
        let drew = one.0.iter().filter(|&&p| p != 7).count();
        assert!(drew > 20_000, "the sky drew {drew} pixels");
        let cloudy = frame(1, true);
        let differ = (0..one.0.len())
            .filter(|&i| cloudy.0[i] != one.0[i])
            .count();
        assert!(differ > 5_000, "clouds changed {differ} pixels");
        for threads in [2, 3, 4, 8] {
            assert!(
                frame(threads, false) == one,
                "{threads} threads drew another sky"
            );
            assert!(
                frame(threads, true) == cloudy,
                "{threads} threads drew other clouds"
            );
        }
    }

    #[test]
    fn the_ruin_is_smoky_glass_with_cracks_that_glow_at_night() {
        use super::super::{
            camera::Drift,
            scene::{Ground, Wall},
            sky::light,
        };
        let luma = |p: &[u8]| {
            (0.299 * f32::from(p[2]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[0])) / 255.0
        };
        let ground = Ground::new(3);
        let drift = Drift::along(3, f64::from(ground.contour_bearing()));
        let wall = Wall::new(3, &ground, &drift);
        let (mut through, mut covered) = (0, 0);
        let mut ratios = [Vec::new(), Vec::new()];
        for k in 0..4 {
            let pose = drift.pose(f64::from(k) * 37.0, |x, z| ground.land(x, z));
            for (n, altitude) in [(0, -25.0f32), (1, 40.0)] {
                let light = light(altitude, 30.0 + 70.0 * k as f32);
                let blocks = |behind: u32| {
                    let mut buffers = Buffers::new();
                    buffers.fit(640, 360);
                    buffers.fb.pixels.fill(behind);
                    buffers.depth.fill(f32::INFINITY);
                    let view = View::new(&pose, buffers.fb.width, buffers.fb.height);
                    stones(&mut buffers, &view, &light, &wall.stones);
                    (buffers, view)
                };
                // What is behind shows through the glass, darkened.
                let (warm, _) = blocks(0xff70_3020);
                let (cool, _) = blocks(0xff20_3070);
                for i in 0..warm.depth.len() {
                    if warm.depth[i].is_finite() {
                        covered += 1;
                        let (a, b) = (warm.fb.pixels[i], cool.fb.pixels[i]);
                        through += usize::from((a >> 16 & 0xff) > (b >> 16 & 0xff) + 4);
                    }
                }
                // The cracks against the faces they are drawn over, the night dark behind.
                let (dark, view) = blocks(0xff08_0a10);
                let mut canvas = vec![0u8; 640 * 360 * 4];
                dark.fb.upscale_into(&mut canvas, 640, 360, 1);
                let before = canvas.clone();
                lines(
                    &mut canvas,
                    (640, 360),
                    &dark,
                    &view,
                    &light,
                    (&wall, &[]),
                    &Pool::new(1),
                );
                for (after, under) in canvas.chunks_exact(4).zip(before.chunks_exact(4)) {
                    let face = luma(under);
                    if after != under && face > 0.01 {
                        ratios[n].push(luma(after) / face);
                    }
                }
            }
        }
        assert!(covered > 800, "{covered} glass pixels");
        assert!(
            through * 10 > covered * 9,
            "{through} of {covered} show through"
        );
        let median = |v: &mut Vec<f32>| {
            assert!(v.len() > 300, "{} crack pixels", v.len());
            v.sort_by(f32::total_cmp);
            v[v.len() / 2]
        };
        let (night, day) = (median(&mut ratios[0]), median(&mut ratios[1]));
        // At night the cracks glow well above the dark glass; by day, lit as it is, less so.
        assert!(night > 2.0, "cracks {night} times the glass at night");
        assert!(
            day < night * 0.8,
            "cracks {day} by day against {night} at night"
        );
    }

    /// A fan of `colour` segments on the ground ahead of `pose`, for the line tests.
    fn lines_ahead(
        pose: &super::super::camera::Pose,
        ground: &super::super::scene::Ground,
        colour: [f32; 3],
    ) -> Vec<Segment> {
        (0..24)
            .map(|k| {
                let bearing = pose.yaw + (k as f32 - 11.5) * 0.04;
                let (s, c) = bearing.sin_cos();
                let at = |d: f32| {
                    let (x, z) = (pose.x + s * d, pose.z + c * d);
                    [x, ground.land(x, z) + 0.05, z]
                };
                Segment {
                    a: at(3.0 + 0.5 * k as f32),
                    b: at(6.0 + k as f32),
                    colour,
                    range: 60.0,
                }
            })
            .collect()
    }

    #[test]
    fn lines_and_the_doubling_are_the_same_on_any_number_of_threads() {
        use super::super::{
            camera::Drift,
            scene::{Ground, Wall},
            sky::light,
        };
        let ground = Ground::new(5);
        let drift = Drift::along(5, f64::from(ground.contour_bearing()));
        let wall = Wall::new(5, &ground, &drift);
        let (width, height) = (641, 361);
        for k in 0..3 {
            let pose = drift.pose(f64::from(k) * 53.0, |x, z| ground.land(x, z));
            let light = light(7.0, (pose.yaw.to_degrees() + 180.0).rem_euclid(360.0));
            let mut buffers = Buffers::new();
            buffers.fit(width, height);
            let view = View::new(&pose, buffers.fb.width, buffers.fb.height);
            land(&mut buffers, &view, &light, &ground, None);
            stones(&mut buffers, &view, &light, &wall.stones);
            let mut alone = vec![0u8; width * height * 4];
            buffers.fb.upscale_into(&mut alone, width, height, 1);
            let ahead = lines_ahead(&pose, &ground, [200.0; 3]);
            let drawn = |canvas: &mut Vec<u8>, pool: &Pool| {
                lines(
                    canvas,
                    (width, height),
                    &buffers,
                    &view,
                    &light,
                    (&wall, &ahead),
                    pool,
                );
            };
            let mut one = alone.clone();
            drawn(&mut one, &Pool::new(1));
            assert!(one != alone, "view {k}: no lines were drawn");
            for shares in [2, 3, 4] {
                let pool = Pool::new(shares);
                let mut doubled = vec![0u8; width * height * 4];
                upscale(&buffers.fb, &mut doubled, width, height, &pool);
                assert!(
                    doubled == alone,
                    "view {k}: {shares} threads doubled other pixels"
                );
                drawn(&mut doubled, &pool);
                assert!(
                    doubled == one,
                    "view {k}: {shares} threads drew other lines"
                );
            }
        }
    }

    #[test]
    fn lines_stay_under_the_sky_ceiling_at_golden_hour() {
        use super::super::{
            camera::Drift,
            scene::{Ground, Wall},
            sky::light,
        };
        use crate::skyfall::palette::luma_stats;
        let ground = Ground::new(5);
        let drift = Drift::along(5, f64::from(ground.contour_bearing()));
        let wall = Wall::new(5, &ground, &drift);
        let mut brightest = 0.0f32;
        for k in 0..4 {
            // The sun low behind the eye, lighting the hillside's lines their brightest.
            let pose = drift.pose(f64::from(k) * 53.0, |x, z| ground.land(x, z));
            let light = light(7.0, (pose.yaw.to_degrees() + 180.0).rem_euclid(360.0));
            let mut buffers = Buffers::new();
            buffers.fit(640, 360);
            let view = View::new(&pose, buffers.fb.width, buffers.fb.height);
            let mut canvas = vec![0u8; 640 * 360 * 4];
            // Lines far brighter than any the garden draws: the ceiling holds them.
            let ahead = lines_ahead(&pose, &ground, [255.0; 3]);
            lines(
                &mut canvas,
                (640, 360),
                &buffers,
                &view,
                &light,
                (&wall, &ahead),
                &Pool::new(1),
            );
            brightest = brightest.max(luma_stats(&canvas).max as f32);
        }
        assert!(brightest > 0.1, "no lines drawn: {brightest}");
        assert!(
            brightest <= LINE_CEILING + 0.015,
            "a line at luma {brightest}"
        );
    }

    #[test]
    fn the_land_is_the_same_on_any_number_of_threads() {
        use super::super::{camera::Drift, sky::light};
        let ground = Ground::new(3);
        let drift = Drift::along(3, f64::from(ground.contour_bearing()));
        let skyline = Skyline::new(&ground, &drift);
        let light = light(35.0, 120.0);
        for at in [0.0, 170.0, 333.0] {
            let pose = drift.pose(at, |x, z| ground.land(x, z));
            let mut one = Buffers::new();
            one.fit(322, 182);
            let view = View::new(&pose, one.fb.width, one.fb.height);
            let samples = land(&mut one, &view, &light, &ground, Some(&skyline));
            for threads in 2..=4 {
                let mut many = Buffers::new();
                many.fit(322, 182);
                let n = land_threaded(
                    &mut many,
                    &view,
                    &light,
                    &ground,
                    Some(&skyline),
                    &Pool::new(threads),
                );
                assert_eq!(n, samples, "{threads} threads");
                assert_eq!(many.open, one.open, "{threads} threads");
                for (i, &o) in one.open.iter().enumerate() {
                    let w = one.fb.width;
                    for y in o..one.fb.height {
                        assert_eq!(many.fb.pixels[y * w + i], one.fb.pixels[y * w + i]);
                        assert_eq!(many.depth[y * w + i], one.depth[y * w + i]);
                    }
                }
            }
        }
    }

    #[test]
    fn the_skyline_saves_samples_and_changes_no_pixel() {
        use super::super::{camera::Drift, sky::light};
        for seed in [1u64, 4, 9] {
            let ground = Ground::new(seed);
            let drift = Drift::new(seed);
            let skyline = Skyline::new(&ground, &drift);
            let light = light(40.0, 30.0);
            let (mut marched, mut cut) = (0u64, 0u64);
            for k in 0..8 {
                let pose = drift.pose(k as f64 * 151.0, |x, z| ground.land(x, z));
                let view = View::new(&pose, 320, 180);
                let mut full = Buffers::new();
                full.fit(640, 360);
                let mut fast = Buffers::new();
                fast.fit(640, 360);
                marched += u64::from(land(&mut full, &view, &light, &ground, None));
                cut += u64::from(land(&mut fast, &view, &light, &ground, Some(&skyline)));
                assert!(
                    full.fb.pixels == fast.fb.pixels,
                    "seed {seed} pose {k}: pixels"
                );
                assert!(full.depth == fast.depth, "seed {seed} pose {k}: depth");
                assert_eq!(full.open, fast.open, "seed {seed} pose {k}: open rows");
                // Starting the march off the eye's feet skips only samples below the screen:
                // one step nearer than the bottom row's sample, the ground was still off it.
                for x in 0..320 {
                    let d = fast.depth[179 * 320 + x];
                    assert!(d.is_finite(), "seed {seed} pose {k}: no land at the bottom");
                    let before = (d - 0.04) / 1.03;
                    assert!((next_sample(before) - d).abs() < 1e-3 * d.max(1.0));
                    if before < 0.4 {
                        continue;
                    }
                    let u = view.across(x as f32 + 0.5);
                    let (dx, dz) = (
                        view.forward[0] + view.right[0] * u,
                        view.forward[2] + view.right[2] * u,
                    );
                    let height =
                        ground.surface(view.eye[0] + dx * before, view.eye[2] + dz * before);
                    let row = view.row_of((height - view.eye[1]) / before);
                    assert!(
                        row >= 179.0,
                        "seed {seed} pose {k} column {x}: ground {before} m off on row {row}"
                    );
                }
            }
            // Positive control: it does stop columns early. Measured: about a fifth of the
            // samples saved (seed 1: 428592 of 533328); most are in front of the canopy, where
            // nothing can be cut. A tenth is the floor.
            assert!(
                cut * 10 < marched * 9,
                "seed {seed}: {cut} of {marched} samples"
            );
        }
    }

    #[test]
    fn projects_ahead_to_the_middle_and_right_to_the_right() {
        let pose = Pose {
            x: 0.0,
            y: 1.6,
            z: 0.0,
            yaw: 0.0,
            pitch: 0.0,
        };
        let view = View::new(&pose, 960, 540);
        let ahead = view.screen(view.camera([0.0, 1.6, 10.0]));
        assert!((ahead.0 - 480.0).abs() < 1e-3 && (ahead.1 - 270.0).abs() < 1e-3);
        // East is to the right facing north; up is up the screen.
        let east = view.screen(view.camera([2.0, 1.6, 10.0]));
        assert!(east.0 > 480.0);
        let up = view.screen(view.camera([0.0, 3.0, 10.0]));
        assert!(up.1 < 270.0);
        // Half the field to the side lands on the edge.
        let edge = view.screen(view.camera([10.0 * (FIELD / 2.0).tan(), 1.6, 10.0]));
        assert!((edge.0 - 960.0).abs() < 0.01, "{edge:?}");
    }

    #[test]
    fn clipping_at_the_near_plane_keeps_what_is_in_front() {
        let face = [
            [0.0, 0.0, -1.0],
            [1.0, 0.0, -1.0],
            [1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ];
        let (out, n) = clip_near(&face);
        assert_eq!(n, 4);
        assert!(out[..n].iter().all(|c| c[2] >= NEAR - 1e-6));
        let (_, n) = clip_near(&[[0.0, 0.0, 1.0]; 4]);
        assert_eq!(n, 4);
        let (_, n) = clip_near(&[[0.0, 0.0, -1.0]; 4]);
        assert_eq!(n, 0);
    }

    #[test]
    fn a_nearer_face_hides_a_farther_one() {
        let mut buffers = Buffers::new();
        buffers.fit(40, 40);
        let square = |z: f32| {
            [
                (2.0, 2.0, 1.0 / z),
                (18.0, 2.0, 1.0 / z),
                (18.0, 18.0, 1.0 / z),
                (2.0, 18.0, 1.0 / z),
            ]
        };
        fill(&mut buffers, 20, 20, &square(5.0), [200.0, 0.0, 0.0]);
        fill(&mut buffers, 20, 20, &square(9.0), [0.0, 200.0, 0.0]);
        let p = buffers.fb.pixels[10 * 20 + 10];
        assert!((p >> 16) & 0xff > 150 && (p >> 8) & 0xff < 10, "{p:08x}");
        assert!((buffers.depth[10 * 20 + 10] - 5.0).abs() < 1e-3);
        assert_eq!(buffers.depth[0], f32::INFINITY);
    }
}
