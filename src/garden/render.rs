//! Drawing the garden, the skyfall way: the sky and the land in chunky 2x2 pixels at half the
//! output's resolution with a depth per pixel, doubled into the canvas, then full-resolution
//! anti-aliased (Wu) lines for the stones' outlines and the ash limbs, depth-tested
//! against the land, and the clock on top. Buffers are made at a new size; a frame allocates
//! nothing.

use std::{
    f32::consts::TAU,
    sync::{
        Mutex, RwLock,
        atomic::{AtomicU32, Ordering},
    },
    time::Instant,
};

use super::{
    camera::{Drift, Pose},
    clouds, finish,
    flora::Segment,
    heavens::{self, SkyGlow},
    lights,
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
    size: (usize, usize),
    /// This frame's stone faces on the screen, for the shares to fill.
    faces: Vec<Face>,
}

/// Rows `first..last` of the half-resolution frame, `width` pixels wide and `height` rows
/// high in all, with their depths: what one share draws in.
pub(super) struct Rows<'a> {
    pub pixels: &'a mut [u32],
    pub depth: &'a mut [f32],
    pub width: usize,
    pub height: usize,
    pub first: usize,
    pub last: usize,
}

impl Rows<'_> {
    /// The index of frame pixel (x, y), a row of these rows.
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> usize {
        (y - self.first) * self.width + x
    }
}

/// A stone face on the half-resolution screen, ready to fill: its corners (column, row and
/// inverse depth), how many, its own light, and the rows it spans.
#[derive(Clone, Copy, Debug)]
struct Face {
    poly: [(f32, f32, f32); MAX_CORNERS],
    n: usize,
    own: [f32; 3],
    rows: (usize, usize),
}

impl Buffers {
    /// All the half-resolution frame's rows, to draw in on one thread.
    #[cfg(test)]
    pub(super) fn rows(&mut self) -> Rows<'_> {
        let (w, h) = (self.fb.width, self.fb.height);
        Rows {
            pixels: &mut self.fb.pixels[..w * h],
            depth: &mut self.depth[..w * h],
            width: w,
            height: h,
            first: 0,
            last: h,
        }
    }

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
            size: (0, 0),
            faces: Vec::new(),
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
/// them. The threads draw the clouds' rows and then, once all are drawn, the sky's.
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
    if pool.shares() == 1 {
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
    // More bands than shares, dealt to them as they come free, so a band that proves heavy,
    // or a share started late, holds up no other.
    let bands = MAX_BANDS;
    let starts = costed_starts(h, bands, |y| sky_cost[y]);
    // The shares draw the cloud rows a band at a time, cut by their cost, each into its own
    // band of the quarter buffer; once every band is done, they blend the sky's rows a band at
    // a time, reading any cloud band.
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
    let (pass, cloud_bands, cloud_starts) = (&pass, &cloud_bands, &cloud_starts);
    if let (Some(field), Some(frame)) = (field, frame) {
        pool.deal(bands, &|_, b| {
            let mut band = cloud_bands[b].write().expect("cloud band lock");
            field.render_rows(&mut band, qw, cloud_starts[b], qh, frame);
        });
    }
    let drawn = ms(started);
    let mut slices = pixel_bands.into_iter().zip(depth_bands);
    let slices: [_; MAX_BANDS] = std::array::from_fn(|_| Mutex::new(slices.next()));
    pool.deal(bands, &|_, b| {
        let (pixels, depths) = take(&slices, b).unwrap_or_default();
        if pixels.is_empty() {
            return;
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
    });
    drawn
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
        #[cfg(target_arch = "x86_64")]
        let fast = is_x86_feature_detected!("sse4.1");
        #[cfg(not(target_arch = "x86_64"))]
        let fast = false;
        self.band_with(pixels, depths, first_row, clouds, fast);
    }

    /// [`SkyPass::band`], with the fast path for plain rows if `fast` (SSE4.1 must be there).
    fn band_with(
        &self,
        pixels: &mut [u32],
        depths: &mut [f32],
        first_row: usize,
        clouds: Option<(&CloudRows, f32)>,
        fast: bool,
    ) {
        let w = self.width;
        let rows = pixels.len() / w.max(1);
        let (glow, disc, disc_colour) = (self.glow, self.disc, self.disc_colour);
        // Luma is linear in the glow: the row's own, and the glow's at full strength.
        let glow_luma = luma(glow);
        // Fog veils the clouds, and a nearly clear sky shows only some of them.
        let clear = (1.0 - self.fog.powf(0.6)) * clouds.map_or(1.0, |c| c.1);
        #[cfg(not(target_arch = "x86_64"))]
        let _ = fast;
        for offset in 0..rows {
            let y = first_row + offset;
            let row = self.sky_rows[y];
            let glow_row = self.glow_rows[y];
            let base = offset * w;
            let row_luma = luma(row);
            #[cfg(target_arch = "x86_64")]
            if fast && self.plain_row(y) {
                let plain = PlainRow {
                    y,
                    row,
                    glow,
                    glow_row,
                    row_luma,
                    glow_luma,
                    clear,
                };
                let cloud_row = clouds.map(|(c, _)| QuarterRow::new(|q| c.row(q), c.height, y));
                // SAFETY: SSE4.1 is present, checked above.
                unsafe {
                    self.row_sse(
                        &plain,
                        &mut pixels[base..base + w],
                        &mut depths[base..base + w],
                        cloud_row.as_ref(),
                    );
                }
                continue;
            }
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

/// What a plain sky row shares along it, for the fast path.
#[cfg(target_arch = "x86_64")]
struct PlainRow {
    y: usize,
    row: [f32; 3],
    glow: [f32; 3],
    glow_row: f32,
    row_luma: f32,
    glow_luma: f32,
    clear: f32,
}

#[cfg(target_arch = "x86_64")]
impl SkyPass<'_> {
    /// Whether row `y` is plain sky: no Milky Way across it and neither the moon's halo nor
    /// the sun's disc near it, so each pixel is its gradient, glow and cloud alone.
    fn plain_row(&self, y: usize) -> bool {
        let centre = y as f32 + 0.5;
        if let Some(s) = &self.stars {
            if s.milky && s.view.rise(centre) > 0.0 {
                return false;
            }
            if let Some(((_, hy), width, _)) = s.glow.halo
                && (centre - hy).abs() < 4.0 * width + 1.0
            {
                return false;
            }
        }
        !matches!(self.disc, Some((_, sy, r)) if (centre - sy).abs() < 8.0 * r + 1.0)
    }

    /// One plain pixel at column `x`, as [`SkyPass::band`] gives it, under `cloud` if any.
    #[inline(always)]
    fn plain_pixel(&self, p: &PlainRow, x: usize, cloud: Option<[f32; 4]>) -> u32 {
        let g = p.glow_row * self.glow_columns[x];
        let k = sky_ease(p.row_luma + p.glow_luma * g);
        let mut rgb = [
            (p.row[0] + p.glow[0] * g) * k,
            (p.row[1] + p.glow[1] * g) * k,
            (p.row[2] + p.glow[2] * g) * k,
        ];
        if let Some([cr, cg, cb, t]) = cloud {
            let clear = p.clear;
            let t = 1.0 - (1.0 - t) * clear;
            rgb = [
                rgb[0] * t + cr * clear,
                rgb[1] * t + cg * clear,
                rgb[2] * t + cb * clear,
            ];
            let k = sky_ease(luma(rgb));
            rgb = rgb.map(|c| c * k);
        }
        dither_pixel(rgb, bayer_threshold(x, p.y))
    }

    /// Row `p.y`'s open pixels into `pixels` and `depths`, four at a time where four in a row
    /// are open: the same bytes as the plain path. `sky_ease` is exactly 1 at and under the
    /// knee, so easing every pixel matches easing only those over it.
    #[target_feature(enable = "sse4.1")]
    unsafe fn row_sse(
        &self,
        p: &PlainRow,
        pixels: &mut [u32],
        depths: &mut [f32],
        cloud_row: Option<&QuarterRow>,
    ) {
        use std::arch::x86_64::*;
        let w = self.width;
        let y = p.y;
        let mut cloud = [[0.0f32, 0.0, 0.0, 1.0]; CLOUD_CHUNK];
        // The dither thresholds along the row, twice over so any four in a row are together.
        let thresholds: [f32; 12] = std::array::from_fn(|i| bayer_threshold(i & 7, y));
        let set = _mm_set1_ps;
        let (knee, inv, tiny, one) = (
            set(SKY_KNEE),
            set(1.0 / (SKY_CEILING - SKY_KNEE)),
            set(1e-6),
            set(1.0),
        );
        let ease = |v: __m128| {
            let over = _mm_max_ps(_mm_sub_ps(v, knee), _mm_setzero_ps());
            let eased = _mm_add_ps(
                knee,
                _mm_div_ps(over, _mm_add_ps(one, _mm_mul_ps(over, inv))),
            );
            _mm_min_ps(_mm_div_ps(eased, _mm_max_ps(v, tiny)), one)
        };
        let luma4 = |r: __m128, g: __m128, b: __m128| {
            _mm_div_ps(
                _mm_add_ps(
                    _mm_add_ps(_mm_mul_ps(set(0.299), r), _mm_mul_ps(set(0.587), g)),
                    _mm_mul_ps(set(0.114), b),
                ),
                set(255.0),
            )
        };
        let (zero, top, half, magic) = (_mm_setzero_ps(), set(255.0), set(0.5), set(8_388_608.0));
        let byte = _mm_set1_epi32(0xff);
        let dither = |v: __m128, t: __m128| {
            let v = _mm_max_ps(
                _mm_sub_ps(_mm_add_ps(_mm_min_ps(_mm_max_ps(v, zero), top), t), half),
                zero,
            );
            _mm_and_si128(_mm_castps_si128(_mm_add_ps(v, magic)), byte)
        };
        let clear = set(p.clear);
        let mut chunk_start = 0;
        while chunk_start < w {
            let chunk_end = (chunk_start + CLOUD_CHUNK).min(w);
            let open = &self.open[chunk_start..chunk_end];
            if open.iter().all(|&o| y >= o) {
                chunk_start = chunk_end;
                continue;
            }
            if let Some(row) = cloud_row {
                row.fill(chunk_start, &mut cloud[..chunk_end - chunk_start]);
            }
            let mut x = chunk_start;
            while x < chunk_end {
                if x + 4 <= chunk_end && self.open[x..x + 4].iter().all(|&o| y < o) {
                    let g = _mm_mul_ps(
                        set(p.glow_row),
                        // SAFETY: x + 4 <= w, the columns' length.
                        unsafe { _mm_loadu_ps(self.glow_columns[x..x + 4].as_ptr()) },
                    );
                    let k = ease(_mm_add_ps(set(p.row_luma), _mm_mul_ps(set(p.glow_luma), g)));
                    let channel = |c: usize| {
                        _mm_mul_ps(_mm_add_ps(set(p.row[c]), _mm_mul_ps(set(p.glow[c]), g)), k)
                    };
                    let (mut r, mut gr, mut b) = (channel(0), channel(1), channel(2));
                    if cloud_row.is_some() {
                        let c = &cloud[x - chunk_start..x - chunk_start + 4];
                        // SAFETY: four [f32; 4] in a row.
                        let (mut c0, mut c1, mut c2, mut c3) = unsafe {
                            (
                                _mm_loadu_ps(c[0].as_ptr()),
                                _mm_loadu_ps(c[1].as_ptr()),
                                _mm_loadu_ps(c[2].as_ptr()),
                                _mm_loadu_ps(c[3].as_ptr()),
                            )
                        };
                        _MM_TRANSPOSE4_PS(&mut c0, &mut c1, &mut c2, &mut c3);
                        let t = _mm_sub_ps(one, _mm_mul_ps(_mm_sub_ps(one, c3), clear));
                        r = _mm_add_ps(_mm_mul_ps(r, t), _mm_mul_ps(c0, clear));
                        gr = _mm_add_ps(_mm_mul_ps(gr, t), _mm_mul_ps(c1, clear));
                        b = _mm_add_ps(_mm_mul_ps(b, t), _mm_mul_ps(c2, clear));
                        let k = ease(luma4(r, gr, b));
                        (r, gr, b) = (_mm_mul_ps(r, k), _mm_mul_ps(gr, k), _mm_mul_ps(b, k));
                    }
                    // SAFETY: the 12 thresholds hold any four from x & 7.
                    let t = unsafe { _mm_loadu_ps(thresholds[(x & 7)..].as_ptr()) };
                    let px = _mm_or_si128(
                        _mm_or_si128(
                            _mm_set1_epi32(0xff00_0000u32 as i32),
                            _mm_slli_epi32::<16>(dither(r, t)),
                        ),
                        _mm_or_si128(_mm_slli_epi32::<8>(dither(gr, t)), dither(b, t)),
                    );
                    // SAFETY: x + 4 <= the row's length.
                    unsafe {
                        _mm_storeu_si128(pixels[x..x + 4].as_mut_ptr().cast(), px);
                        _mm_storeu_ps(depths[x..x + 4].as_mut_ptr(), set(f32::INFINITY));
                    }
                    x += 4;
                } else {
                    if y < self.open[x] {
                        let c = cloud_row.map(|_| cloud[x - chunk_start]);
                        pixels[x] = self.plain_pixel(p, x, c);
                        depths[x] = f32::INFINITY;
                    }
                    x += 1;
                }
            }
            chunk_start = chunk_end;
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
        let emit = lights::emission(light.altitude);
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

/// The frame's pixels and depths as the land's runs of columns write them, each run its own
/// columns, at once.
struct Columns {
    pixels: *mut u32,
    depth: *mut f32,
    len: usize,
}

// SAFETY: the runs write disjoint columns: no pixel is written by two shares, nor read while
// the land is marched.
unsafe impl Sync for Columns {}

impl Columns {
    /// # Safety
    /// No other share may write pixel `i` at the same time.
    #[inline]
    unsafe fn put(&self, i: usize, pixel: u32, z: f32) {
        assert!(i < self.len, "pixel {i} outside the frame");
        // SAFETY: in bounds, and this share's alone by the caller's word.
        unsafe {
            *self.pixels.add(i) = pixel;
            *self.depth.add(i) = z;
        }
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

/// The land's columns a run at the least, a whole number of cache lines of a row, so that runs
/// side by side seldom share one; and the most runs.
const LAND_COLUMNS: usize = 32;
const MOST_LAND: usize = 64;

/// The land, marched out from the eye along each half-resolution column, nearest first. With
/// more than one share in the pool, the shares take runs of columns as they come free, each
/// writing its own columns of the frame: the same pixels either way. Allocates nothing.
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
    // Columns: runs of a few dozen dealt to the shares as they come free, so a heavy stretch
    // of the land, or a share started late, holds up no other. Each run writes its own columns
    // of the frame straight in: a run's columns are written row after row, a few cache lines
    // a row, which stay at hand from one column to the next.
    let per = LAND_COLUMNS.max(w.div_ceil(MOST_LAND));
    let counts: [AtomicU32; MAX_THREADS] = std::array::from_fn(|_| AtomicU32::new(0));
    let frame = Columns {
        pixels: buffers.fb.pixels.as_mut_ptr(),
        depth: buffers.depth.as_mut_ptr(),
        len: (w * h)
            .min(buffers.fb.pixels.len())
            .min(buffers.depth.len()),
    };
    let mut runs = buffers.open.chunks_mut(per);
    let runs: [_; MOST_LAND] = std::array::from_fn(|_| Mutex::new(runs.next()));
    let (march, frame) = (&march, &frame);
    pool.deal(w.div_ceil(per), &|share, c| {
        let Some(open) = take(&runs, c) else {
            return;
        };
        let mut count = 0;
        for (i, open) in open.iter_mut().enumerate() {
            let x = c * per + i;
            let (o, steps) = march.column(x, |y, pixel, z| {
                // SAFETY: only this run writes column `x`, and (x, y) lies in the frame.
                unsafe { frame.put(y * w + x, pixel, z) }
            });
            *open = o;
            count += steps;
        }
        counts[share].fetch_add(count, Ordering::Relaxed);
    });
    counts.iter().map(|c| c.load(Ordering::Relaxed)).sum()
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

/// Half-resolution rows a chunk of [`finish_frame`] at the least: two quarter-resolution
/// rows, so a chunk holds whole blocks of the bloom's gather.
const FINISH_ROWS: usize = 8;
/// The most chunks [`finish_frame`] deals out.
pub const MOST_FINISH: usize = 192;

/// What [`finish_frame`] runs on each half-resolution row before it is graded and doubled:
/// the row's index, its index in its chunk, the row, the deep row to fill from it (the fog
/// laid on, nothing rounded), and the chunk's share of the two quarter-resolution buffers.
pub type FinishRow<'a, A, B> =
    dyn Fn(usize, usize, &[u32], &mut [[u16; 4]], (&mut [A], &mut [B])) + Sync + 'a;

/// The frame's finish, in one pass over the canvas: chunks of whole half-resolution rows
/// dealt as the shares come free, each row made deep by `each` (the glow gathered, the fog,
/// bloom and shafts laid on) while it is at hand, graded by `grade`, then doubled onto the
/// canvas with each canvas pixel dithered to eight bits by `noise`. `quarter` are two
/// buffers of quarter-resolution rows `quarter_width` wide, handed out alongside: a chunk of
/// half-resolution rows gets the quarter-resolution rows they fall in; either may be empty.
/// `deep` holds a row for each chunk: [`MOST_FINISH`] rows of the half-resolution width.
pub fn finish_frame<A: Send, B: Send>(
    (fb, canvas): (&Fb, &mut [u8]),
    (width, height): (usize, usize),
    pool: &Pool,
    (a, b, quarter_width): (&mut [A], &mut [B], usize),
    (grade, noise, deep): (&finish::Grade, &finish::BlueNoise, &mut [[u16; 4]]),
    each: &FinishRow<'_, A, B>,
) {
    let (fw, fh) = (fb.width, fb.height);
    if fw == 0 || fh == 0 {
        return;
    }
    let row_bytes = width * 4;
    let rows = FINISH_ROWS * fh.div_ceil(FINISH_ROWS * MOST_FINISH).max(1);
    let quarter = rows / FINISH_ROWS * 2 * quarter_width.max(1);
    let mut canvas = canvas[..row_bytes * height].chunks_mut(2 * rows * row_bytes);
    let mut pixels = fb.pixels[..fw * fh].chunks(rows * fw);
    let mut a = a.chunks_mut(quarter);
    let mut b = b.chunks_mut(quarter);
    let mut deep = deep.chunks_exact_mut(fw);
    let slots: [_; MOST_FINISH] = std::array::from_fn(|_| {
        Mutex::new(
            pixels
                .next()
                .zip(canvas.next())
                .zip(deep.next())
                .map(|((p, c), d)| (p, c, d, a.next(), b.next())),
        )
    });
    pool.deal(fh.div_ceil(rows).min(MOST_FINISH), &|_, c| {
        let Some((pixels, canvas, deep, a, b)) = take(&slots, c) else {
            return;
        };
        let (a, b) = (a.unwrap_or_default(), b.unwrap_or_default());
        for (r, row) in pixels.chunks(fw).enumerate() {
            let y = c * rows + r;
            each(y, r, row, deep, (&mut *a, &mut *b));
            grade.row(deep);
            for k in 0..2 {
                let at = (2 * r + k) * row_bytes;
                if let Some(out) = canvas.get_mut(at..at + row_bytes) {
                    finish::pack_row(deep, noise, 2 * y + k, out);
                }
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
    let emit = lights::emission(light.altitude);
    let up = normal[1].max(0.0);
    let moss = emit * stone.moss * up * up;
    let own = std::array::from_fn(|i| lit[i] + RUIN_MOSS[i] * moss);
    haze(own, light, distance)
}

/// Fills a convex face of smoky glass: what is behind shows through it, darkened and tinted,
/// with the face's own light over it; depth tested and written like `fill`.
fn fill_glass(rows: &mut Rows, poly: &[(f32, f32, f32)], own: [f32; 3]) {
    let w = rows.width;
    let (y0, y1) = poly_rows(poly, rows.height);
    for y in y0.max(rows.first)..y1.min(rows.last) {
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
            let i = rows.at(x, y);
            if depth < rows.depth[i] {
                rows.depth[i] = depth;
                let p = rows.pixels[i];
                let was = [(p >> 16) & 0xff, (p >> 8) & 0xff, p & 0xff].map(|v| v as f32);
                let c = std::array::from_fn(|k| was[k] * RUIN_TINT[k] + own[k]);
                rows.pixels[i] = dither_pixel(c, bayer_threshold(x, y));
            }
        }
    }
}

/// The wall's stones: each face the eye sees, filled at half resolution with its depth tested
/// against the land and the other stones.
pub fn stones(buffers: &mut Buffers, view: &View, light: &Light, stones: &[Stone], pool: &Pool) {
    let h = buffers.fb.height;
    let mut faces = std::mem::take(&mut buffers.faces);
    faces.clear();
    // Once, the first time: every face of every stone at the most.
    faces.reserve(stones.len() * Stone::FACE_COUNT);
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
            let mut poly = [(0.0f32, 0.0f32, 0.0f32); MAX_CORNERS];
            for k in 0..n {
                let (sx, sy) = view.screen(clipped[k]);
                poly[k] = (sx, sy, 1.0 / clipped[k][2]);
            }
            let rows = poly_rows(&poly[..n], h);
            if rows.0 >= rows.1 {
                continue;
            }
            let distance = clipped[..n].iter().map(|c| c[2]).fold(f32::MAX, f32::min);
            let own = ruin_glow(stone, normal, light, distance);
            faces.push(Face { poly, n, own, rows });
        }
    }
    // The faces in order, each share its own rows of them: the same pixels however shared.
    rows_dealt(buffers, pool, &|rows| {
        for face in &faces {
            if face.rows.1 > rows.first && face.rows.0 < rows.last {
                fill_glass(rows, &face.poly[..face.n], face.own);
            }
        }
    });
    buffers.faces = faces;
}

/// The half-resolution rows a polygon covers, of `h`: those whose middles it spans.
pub(super) fn poly_rows(poly: &[(f32, f32, f32)], h: usize) -> (usize, usize) {
    let top = poly.iter().map(|p| p.1).fold(f32::MAX, f32::min);
    let bottom = poly.iter().map(|p| p.1).fold(f32::MIN, f32::max);
    (
        (top - 0.5).ceil().max(0.0) as usize,
        ((bottom - 0.5).floor() + 1.0).clamp(0.0, h as f32) as usize,
    )
}

/// The least rows of the half-resolution frame a share of [`rows_dealt`] takes.
const DEALT_ROWS: usize = 16;

/// Runs `draw` over chunks of the half-resolution frame's rows, dealt to the shares as they
/// come free: each chunk its own rows, so what is drawn row by row comes out the same however
/// many share the work.
pub(super) fn rows_dealt(buffers: &mut Buffers, pool: &Pool, draw: &(dyn Fn(&mut Rows) + Sync)) {
    let (w, h) = (buffers.fb.width, buffers.fb.height);
    if w == 0 || h == 0 {
        return;
    }
    // On one share, the whole frame at once: what any chunking must match.
    let rows = if pool.shares() == 1 {
        h
    } else {
        DEALT_ROWS.max(h.div_ceil(MOST_DEALT))
    };
    let mut chunks = buffers.fb.pixels[..w * h]
        .chunks_mut(rows * w)
        .zip(buffers.depth[..w * h].chunks_mut(rows * w))
        .enumerate()
        .map(|(k, (pixels, depth))| Rows {
            first: k * rows,
            last: k * rows + pixels.len() / w,
            pixels,
            depth,
            width: w,
            height: h,
        });
    let chunks: [_; MOST_DEALT] = std::array::from_fn(|_| Mutex::new(chunks.next()));
    pool.deal(h.div_ceil(rows).min(MOST_DEALT), &|_, c| {
        if let Some(mut rows) = take(&chunks, c) {
            draw(&mut rows);
        }
    });
}

/// Fills a convex polygon given by its half-resolution corners (column, row, 1/depth), testing
/// and writing depth. 1/depth is affine across the screen for a flat face.
pub(super) fn fill(rows: &mut Rows, poly: &[(f32, f32, f32)], colour: [f32; 3]) {
    let w = rows.width;
    let (y0, y1) = poly_rows(poly, rows.height);
    for y in y0.max(rows.first)..y1.min(rows.last) {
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
            let i = rows.at(x, y);
            if depth < rows.depth[i] {
                rows.depth[i] = depth;
                rows.pixels[i] = dither_pixel(colour, bayer_threshold(x, y));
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
    // A few chunks more than shares, dealt as they come free: each projects every line again,
    // so not many.
    let rows = height.div_ceil(LINE_CHUNKS);
    dealt_by(canvas, (width, height), pool, rows, &|band| {
        lines_in(band, buffers, view, light, things);
    });
}

/// The chunks [`lines`] deals out.
const LINE_CHUNKS: usize = 8;

/// The most canvas chunks [`dealt`] hands out.
const MOST_DEALT: usize = 96;

/// Runs `draw` over chunks of a few dozen canvas rows dealt to the shares as they come
/// free, so that lines crowded low in the frame (on the ground, near the eye) are shared out
/// evenly.
pub(super) fn dealt(
    canvas: &mut [u8],
    (width, height): (usize, usize),
    pool: &Pool,
    draw: &(dyn Fn(&mut Band) + Sync),
) {
    // Tall enough that a line crossing a chunk's edge is not walked twice over much of it.
    dealt_by(
        canvas,
        (width, height),
        pool,
        48.max(height.div_ceil(MOST_DEALT)),
        draw,
    );
}

/// As [`dealt`], in chunks of `rows` canvas rows.
fn dealt_by(
    canvas: &mut [u8],
    (width, height): (usize, usize),
    pool: &Pool,
    rows: usize,
    draw: &(dyn Fn(&mut Band) + Sync),
) {
    // On one share, the whole canvas at once: what any chunking must match.
    let rows = if pool.shares() == 1 {
        height.max(1)
    } else {
        rows.max(height.div_ceil(MOST_DEALT)).max(1)
    };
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
    pool.deal(height.div_ceil(rows).min(MOST_DEALT), &|_, c| {
        if let Some(mut band) = take(&bands, c) {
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
    let emit = lights::emission(light.altitude);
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
    #[cfg(target_arch = "x86_64")]
    fn the_fast_sky_lays_the_same_bytes_as_the_plain_one() {
        if !is_x86_feature_detected!("sse4.1") {
            return;
        }
        // Random skies, glows and clouds over a ragged skyline, with the sun's disc in some
        // rows and the Milky Way and the moon's halo in others: every byte as the plain path
        // lays it, and the rows the fast path took many.
        let mut rng = crate::skyfall::noise::Rng::new(7);
        let (w, h, qw, qh) = (203, 60, 102, 30);
        // A night's glow: random brightness, cells and slants, under a level view, so the
        // band covers the rows over the horizon and none under it.
        let table: Vec<f32> = (0..heavens::ALT_CELLS * heavens::AZ_CELLS)
            .map(|_| rng.unit())
            .collect();
        let tan_cells: Vec<u16> = (0..heavens::TAN_CELLS)
            .map(|_| rng.below(heavens::ALT_CELLS * 16) as u16)
            .collect();
        let azimuth: Vec<u16> = (0..w)
            .map(|_| rng.below(heavens::AZ_CELLS * 16) as u16)
            .collect();
        let slant: Vec<f32> = (0..w).map(|_| rng.range(0.7, 1.0)).collect();
        let pose = Pose {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            yaw: 0.3,
            pitch: 0.0,
        };
        let view = View::new(&pose, w, h);
        assert!(view.rise(0.5) > 0.0 && view.rise(h as f32 - 0.5) < 0.0);
        let mut plain_rows = 0;
        for trial in 0..36 {
            let milky = if trial % 3 == 1 {
                [
                    rng.range(0.0, 30.0),
                    rng.range(0.0, 30.0),
                    rng.range(0.0, 40.0),
                ]
            } else {
                [0.0; 3]
            };
            let halo = (trial % 4 == 2).then(|| {
                let centre = (rng.range(0.0, w as f32), rng.range(0.0, h as f32));
                (centre, 2.5, [20.0, 23.0, 30.0])
            });
            let glow = SkyGlow {
                table: &table,
                tan_cells: &tan_cells,
                milky,
                halo,
            };
            let sky_rows: Vec<[f32; 3]> = (0..h)
                .map(|_| {
                    [
                        rng.range(0.0, 120.0),
                        rng.range(0.0, 120.0),
                        rng.range(0.0, 140.0),
                    ]
                })
                .collect();
            let glow_rows: Vec<f32> = (0..h).map(|_| rng.unit()).collect();
            let glow_columns: Vec<f32> = (0..w).map(|_| rng.unit()).collect();
            let open: Vec<usize> = (0..w).map(|_| rng.below(h + 10)).collect();
            let quarter: Vec<[f32; 4]> = (0..qw * qh)
                .map(|_| {
                    let t = rng.unit();
                    let lit = (1.0 - t) * rng.range(0.0, 200.0);
                    [lit, lit * 0.9, lit * 1.1, t]
                })
                .collect();
            let pass = SkyPass {
                width: w,
                sky_rows: &sky_rows,
                glow_rows: &glow_rows,
                glow_columns: &glow_columns,
                open: &open,
                glow: [
                    rng.range(0.0, 160.0),
                    rng.range(0.0, 110.0),
                    rng.range(0.0, 60.0),
                ],
                disc: (trial % 3 == 0)
                    .then(|| (rng.range(0.0, w as f32), rng.range(0.0, h as f32), 1.5)),
                disc_colour: [250.0, 230.0, 200.0],
                fog: if trial % 4 == 1 { 0.0 } else { rng.unit() },
                stars: (milky != [0.0; 3] || halo.is_some()).then(|| Stars {
                    glow: &glow,
                    azimuth: &azimuth,
                    slant: &slant,
                    view: &view,
                    milky: milky != [0.0; 3],
                }),
            };
            let rows = CloudRows::whole(&quarter, qw, qh);
            let clouds = (trial % 2 == 0).then_some((&rows, rng.unit()));
            let lay = |fast: bool| {
                let mut pixels = vec![0u32; w * h];
                let mut depths = vec![0.0f32; w * h];
                pass.band_with(&mut pixels, &mut depths, 0, clouds, fast);
                (pixels, depths)
            };
            let (plain, fast) = (lay(false), lay(true));
            let bad = (0..w * h)
                .find(|&i| plain.0[i] != fast.0[i] || plain.1[i].to_bits() != fast.1[i].to_bits());
            assert!(bad.is_none(), "trial {trial}: pixel {bad:?}");
            plain_rows += (0..h).filter(|&y| pass.plain_row(y)).count();
        }
        assert!(plain_rows > 36 * h / 2, "{plain_rows} plain rows");
    }

    #[test]
    fn the_finish_makes_each_row_deep_once_then_doubles_it() {
        // With the identity grade and whole 8-bit steps, the finish lays the same bytes as a
        // plain doubling of what each row was made: the dither changes nothing on a step.
        let (grade, noise) = (finish::Grade::identity(), finish::blue_noise());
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
            let mut counts = vec![0u32; qw * fh.div_ceil(4)];
            let mut opens = vec![0u8; counts.len()];
            let mut deep = vec![[0u16; 4]; MOST_FINISH * fw];
            for shares in [1, 3, 4] {
                let mut done = Fb {
                    width: fw,
                    height: fh,
                    pixels: fb.pixels.clone(),
                };
                done.pixels.iter_mut().for_each(|p| *p ^= 0x0000_ff00);
                let mut want = vec![0u8; width * height * 4];
                upscale(&done, &mut want, width, height, &Pool::new(1));
                let mut got = vec![0u8; width * height * 4];
                counts.fill(0);
                finish_frame(
                    (&fb, &mut got),
                    (width, height),
                    &Pool::new(shares),
                    (&mut counts, &mut opens, qw),
                    (&grade, noise, &mut deep),
                    &|y, r, row, deep, (counts, _)| {
                        assert_eq!((y - r) % 8, 0);
                        finish::deepen(row, deep);
                        deep.iter_mut().for_each(|d| d[1] ^= 0xff00);
                        // Each row finds its own quarter-resolution row in the chunk.
                        counts[r / 4 * qw] += 1;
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
                    stones(&mut buffers, &view, &light, &wall.stones, &Pool::new(1));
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
            stones(&mut buffers, &view, &light, &wall.stones, &Pool::new(1));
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
    fn the_stones_are_the_same_on_any_number_of_threads() {
        use super::super::{camera::Drift, scene::Wall, sky::light};
        let ground = Ground::new(3);
        let drift = Drift::along(3, f64::from(ground.contour_bearing()));
        let wall = Wall::new(3, &ground, &drift);
        let light = light(-20.0, 120.0);
        let mut drew = 0;
        for k in 0..12 {
            let pose = drift.pose(f64::from(k) * 37.0, |x, z| ground.land(x, z));
            let frame = |threads: usize| {
                let mut buffers = Buffers::new();
                buffers.fit(640, 360);
                buffers.fb.pixels.fill(0xff40_3020);
                buffers.depth.fill(f32::INFINITY);
                let view = View::new(&pose, buffers.fb.width, buffers.fb.height);
                stones(
                    &mut buffers,
                    &view,
                    &light,
                    &wall.stones,
                    &Pool::new(threads),
                );
                (buffers.fb.pixels.clone(), buffers.depth.clone())
            };
            let one = frame(1);
            drew += one.1.iter().filter(|d| d.is_finite()).count();
            for threads in [2, 3, 4] {
                assert!(frame(threads) == one, "{threads} threads drew other stones");
            }
        }
        assert!(drew > 1000, "the stones drew {drew} pixels");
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
        fill(&mut buffers.rows(), &square(5.0), [200.0, 0.0, 0.0]);
        fill(&mut buffers.rows(), &square(9.0), [0.0, 200.0, 0.0]);
        let p = buffers.fb.pixels[10 * 20 + 10];
        assert!((p >> 16) & 0xff > 150 && (p >> 8) & 0xff < 10, "{p:08x}");
        assert!((buffers.depth[10 * 20 + 10] - 5.0).abs() < 1e-3);
        assert_eq!(buffers.depth[0], f32::INFINITY);
    }
}
