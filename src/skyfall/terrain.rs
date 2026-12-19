//! The ground, seen from a ship's bridge: the cove's sea, and the land wrapped round it
//! (world.rs) with cliffs and beaches, foothills, mountains and prairie behind. Faces are
//! filled darkly at half resolution, lit by the sun, and a bottle green wireframe is drawn
//! over them at full resolution.
//!
//! Everything is world-fixed: the ship rounds the cove and the land moves with true
//! parallax. The grid is a geometry clipmap, `LEVELS` nested squares centred on the
//! ship, each with twice the spacing of the one inside it. It is turned 45 degrees from the
//! view's resting direction, so neither family of lines converges on screen. Each level keeps
//! its ground in a toroidal store, made once as squares come into range. Near each level's
//! outer edge its in-between vertices morph onto the next level's, so the levels meet without
//! seams or popping. Each frame works out only the part of each level inside the view wedge.

use std::{
    f64::consts::{FRAC_1_SQRT_2, TAU},
    sync::RwLock,
};

pub use super::world::{Sea, TODAY};

use super::{
    king::{King, MAX_KINGS},
    meteors::{MAX_RINGS, RING_GLOW_HEIGHT, Ring, ring_height, ring_slope},
    mood::{Mood, NIGHT},
    noise::{Perlin, Rng},
    palette::hex,
    sky::{Sun, gradient, smoothstep},
    vector::{Band, End, ceil, floor, line},
    world,
};

/// Eye height over the sea on the ship's bridge, in metres.
pub const CAMERA_HEIGHT: f32 = 30.0;
pub const LEVELS: usize = 6;
/// How many cells each level reaches either way from its centre. The sea levels near the
/// ship are small, since a low eye sees their far cells as slivers; level 3, at 64 metres,
/// holds the mountains. `SIDE` and `STORE` are the largest level's, as array strides.
const HALVES: [i64; LEVELS] = [64, 64, 64, 96, 128, 128];
const MAX_HALF: i64 = 128;
const SIDE: usize = 2 * MAX_HALF as usize + 1;
/// The store and the heights keep one more vertex all round, for normals and morphs.
const STORE: usize = SIDE + 2;
const SPACING: f64 = 8.0;
/// A row or column with no visible vertex: it spans no canvas rows.
const EMPTY_Y: (f32, f32) = (f32::MAX, f32::MIN);
/// How far the worked-out wedge reaches past the field of view: an angle in radians, and
/// vertices either side.
const WEDGE_MARGIN: f64 = 0.05;
const INDEX_MARGIN: i64 = 2;

/// Cliff noise runs along the coast at this many noise units per radian of bearing (about
/// 250 m of shore a unit).
const CLIFF_ALONG: f64 = 6.0;

/// How the cliffs run at a place: see [`Terrain::cliff_shape`].
struct CliffShape {
    height: f32,
    width: f32,
    terrace: f32,
    gully: f32,
}

/// Each run's land: its tallest peaks (m), how sharp its ridges (the power on the ridged
/// noise), how rough (the ridged noise's gain), how much its high ground is stepped into
/// plateaus and escarpments, and its tree and snow lines (m). Drawn from the seed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Relief {
    pub peak: f32,
    pub sharp: f32,
    pub rough: f32,
    pub plateau: f32,
    pub biomes: Biomes,
}

/// The heights the land's cover changes at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Biomes {
    pub treeline: f32,
    pub snowline: f32,
}

const PEAK: (f32, f32) = (500.0, 1500.0);
const SHARP: (f32, f32) = (1.0, 1.8);
const ROUGH: (f32, f32) = (0.4, 0.6);
const PLATEAU_CHANCE: f32 = 0.35;
const PLATEAU_STEP: f32 = 140.0;
const TREELINE: (f32, f32) = (260.0, 480.0);
/// The snow line, as a share of the peaks' height, and never under this far above the trees.
const SNOWLINE: (f32, f32) = (0.55, 0.8);
const SNOW_OVER_TREES: f32 = 220.0;

impl Relief {
    /// The land for the run with `seed`.
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng::new(seed ^ 0x5245_4c46);
        let peak = rng.range(PEAK.0, PEAK.1);
        let sharp = rng.range(SHARP.0, SHARP.1);
        let rough = rng.range(ROUGH.0, ROUGH.1);
        let plateau = if rng.unit() < PLATEAU_CHANCE {
            rng.range(0.5, 1.0)
        } else {
            0.0
        };
        let treeline = rng.range(TREELINE.0, TREELINE.1);
        let snowline = (peak * rng.range(SNOWLINE.0, SNOWLINE.1)).max(treeline + SNOW_OVER_TREES);
        Self {
            peak,
            sharp,
            rough,
            plateau,
            biomes: Biomes { treeline, snowline },
        }
    }
}

/// The land's covers, in [`biome_weights`]'s order.
pub const SAND: usize = 0;
pub const FOREST: usize = 1;
pub const GRASS: usize = 2;
pub const CLIFF_ROCK: usize = 3;
pub const SCREE: usize = 4;
pub const SNOW: usize = 5;
/// Each cover's tint on the mood's land colour: a multiplier per channel (red, green, blue)
/// and how much of the colour's own saturation it keeps. Subtle: under the mood's light.
const COVER_TINTS: [[f32; 4]; 6] = [
    // Sand: warm, a little lighter.
    [1.28, 1.12, 0.82, 0.6],
    // Forest: deep green, darker.
    [0.62, 0.84, 0.64, 0.7],
    // Alpine grass: muted olive and tan.
    [1.02, 0.98, 0.68, 0.6],
    // Cliff rock: grey-brown.
    [1.02, 0.92, 0.84, 0.5],
    // Scree and bare rock: grey.
    [0.98, 0.98, 1.0, 0.3],
    // Snow: pale, lighter, little colour of its own.
    [1.38, 1.42, 1.5, 0.25],
];
/// A line's tint is this share of its cover's.
const LINE_TINT: f32 = 0.3;

/// How much of each cover the land carries at `height` (m), with this `slope` (rise per
/// metre), facing south by `south` (-1 north-facing, towards the sun at this latitude, to 1
/// south-facing), `inland` metres from the shore, and a `noise` term (-1 to 1).
pub fn biome_weights(
    height: f32,
    slope: f32,
    south: f32,
    inland: f32,
    noise: f32,
    biomes: &Biomes,
) -> [f32; 6] {
    let steep = smoothstep(0.75, 1.3, slope);
    let sand = (1.0 - smoothstep(4.0, 9.0, height))
        * (1.0 - smoothstep(0.12, 0.3, slope))
        * (1.0 - smoothstep(120.0, 260.0, inland));
    let snowline = biomes.snowline - 140.0 * south + 60.0 * noise;
    let snow =
        smoothstep(snowline - 40.0, snowline + 40.0, height) * (1.0 - smoothstep(0.8, 1.4, slope));
    let treeline = biomes.treeline + 70.0 * noise;
    let above = smoothstep(treeline - 35.0, treeline + 35.0, height);
    let rest = 1.0 - sand.max(snow);
    let weights = [
        sand * (1.0 - snow),
        rest * (1.0 - above) * (1.0 - steep),
        rest * above * (1.0 - steep),
        rest * (1.0 - above) * steep,
        rest * above * steep,
        snow,
    ];
    let total: f32 = weights.iter().sum();
    weights.map(|w| w / total.max(1e-6))
}

/// The tint of a mix of covers: see [`COVER_TINTS`].
pub fn biome_tint(weights: &[f32; 6]) -> [f32; 4] {
    std::array::from_fn(|i| {
        weights
            .iter()
            .zip(&COVER_TINTS)
            .map(|(w, t)| w * t[i])
            .sum()
    })
}

/// No tint: the sea, and anything uncovered.
pub const NO_TINT: [f32; 4] = [1.0, 1.0, 1.0, 1.0];

/// `colour` under a cover's `tint`: towards its own grey by the tint's saturation, then
/// multiplied.
fn tinted(colour: [f32; 3], tint: [f32; 4]) -> [f32; 3] {
    let y = 0.2126 * colour[0] + 0.7152 * colour[1] + 0.0722 * colour[2];
    std::array::from_fn(|i| (y + (colour[i] - y) * tint[3]) * tint[i])
}

/// The shore wanders this far (m) either way of the cove's outline, by noise.
const SHORE_WANDER: f32 = 100.0;
/// A beach climbs this steeply from the water (m per m), to at most this high (m).
const BEACH_SLOPE: f32 = 0.03;
const BEACH_TOP: f32 = 8.0;
/// How far (m) behind a beach the hills begin.
const BEACH_WIDTH: f32 = 200.0;
/// Zone edges, in metres inland from the shore.
const FOOTHILLS_IN: (f32, f32) = (0.0, 700.0);
const FOOTHILLS_OUT: (f32, f32) = (2500.0, 3500.0);
const MOUNTAINS_IN: (f32, f32) = (700.0, 1600.0);
const MOUNTAINS_OUT: (f32, f32) = (4300.0, 5400.0);
const PRAIRIE: (f32, f32) = (3800.0, 5000.0);
const FOOTHILL: f32 = 180.0;
/// Across a coastal plain: the share of the land's relief taken away (the mountains), and of
/// the foothills and the prairie's rise.
const PLAIN_DROP: (f32, f32) = (0.95, 0.85);

/// How far light wraps past a slope's edge-on angle to the sun, as a share of a right angle's
/// cosine: flanks turned towards a low sun catch it even when they face away a little.
const WRAP: f32 = 0.5;
/// Lines fade out between these on-screen gaps to their neighbours, in canvas pixels.
const THIN_GAP: (f32, f32) = (4.0, 10.0);
const PULSE_STRENGTH: f32 = 0.5;
/// Ring-wave faces: relief added per ring-crest height of `RING_GLOW_HEIGHT`, and per unit of
/// the ring's slope towards the sun; levels this fine or finer carry rings, the coarsest of
/// them at `RING_COARSE_SHARE` of their height.
const RING_SHADE: f32 = 0.6;
const RING_TILT: f32 = 8.0;
const RING_SPACING: f32 = 32.0;
const RING_COARSE_SHARE: f32 = 0.7;
/// A sea vertex counts as ringed past this height (m) or slope.
const RINGED: (f32, f32) = (0.04, 0.002);
/// A king wave fills the sea's faces where it lifts the water more than this (m).
const KING_FILL: f32 = 0.8;
/// A shockwave's ring speed, width and life, in metres, metres and seconds.
const SHOCK_SPEED: f32 = 1400.0;
const SHOCK_WIDTH: f32 = 220.0;
const SHOCK_LIFE: f32 = 6.0;
pub const MAX_IMPACTS: usize = 4;

/// A meteor strike, for the shockwave through the wireframe, at a world position in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Impact {
    pub x: f64,
    pub z: f64,
    pub time: f64,
}

/// How much a shockwave lifts line brightness at world point (x, z) at `time`: a ring
/// spreading from the impact and fading over its life.
pub fn shock_lift(impact: &Impact, time: f64, x: f64, z: f64) -> f32 {
    let age = (time - impact.time) as f32;
    if !(0.0..SHOCK_LIFE).contains(&age) {
        return 0.0;
    }
    let (dx, dz) = ((x - impact.x) as f32, (z - impact.z) as f32);
    let dist = (dx * dx + dz * dz).sqrt();
    let off = (dist - SHOCK_SPEED * age) / SHOCK_WIDTH;
    if off.abs() > 3.0 {
        return 0.0;
    }
    (-off * off).exp() * (1.0 - age / SHOCK_LIFE)
}

/// A world point in grid cells of `spacing` along the grid's axes. Vertex (i, k) sits at
/// world (x, z) = spacing / √2 * (i + k, k - i).
fn grid_position(x: f64, z: f64, spacing: f64) -> (f64, f64) {
    let scale = FRAC_1_SQRT_2 / spacing;
    ((x - z) * scale, (x + z) * scale)
}

/// The nearest even grid index, so a level's centre is always on the next level's grid.
fn snap_even(g: f64) -> i64 {
    2 * (g * 0.5).round() as i64
}

/// One grid vertex this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vertex {
    /// Full-resolution canvas position.
    pub sx: f32,
    pub sy: f32,
    /// Distance along the view.
    pub depth: f32,
    /// Line brightness, 0 to 1, before fading.
    pub bright: f32,
    /// How much land rather than sea, 0 to 1.
    pub land: f32,
    /// How far an in-between vertex has morphed onto the coarser level; its lines fade by it.
    pub morph: f32,
    /// Shockwave brightness lift.
    pub lift: f32,
    /// How much the lines through this vertex along `i`, and along `k`, show: they thin out
    /// where the neighbouring parallel line comes within a few pixels on screen.
    pub thin_row: f32,
    pub thin_col: f32,
    /// The face shading curve, worked out here once rather than per face.
    pub relief: f32,
    pub visible: bool,
    /// The ground beyond this vertex, walking away from the eye, does not rise above it on
    /// screen: a silhouette can start here.
    pub crest: bool,
    /// A ring wave moves the sea here: its faces are filled, shaded by the ring, rather than
    /// left to compose's flat paint.
    pub ringed: bool,
    /// The land's cover here, as a tint: see [`biome_tint`].
    pub tint: [f32; 4],
    /// How much of the moon's glade this vertex's lines carry, 0 to 1: their colour goes
    /// that far toward [`GLADE_COLOUR`].
    pub glade: f32,
}

/// What a frame's terrain needs from the scene.
#[derive(Clone, Copy, Debug)]
pub struct TerrainFrame {
    /// The eye's world position, in metres, and its height over the sea.
    pub camera_x: f64,
    pub camera_z: f64,
    pub camera_height: f32,
    pub time: f64,
    pub sin_yaw: f32,
    pub cos_yaw: f32,
    /// The full-resolution canvas projection: focal length, principal point, and the pitch.
    pub focal: f32,
    pub cx: f32,
    pub cy: f32,
    pub sin_pitch: f32,
    pub cos_pitch: f32,
    /// The tangent of the widest horizontal angle off the view centre the frame shows.
    pub wedge_tan: f32,
    pub impacts: [Option<Impact>; MAX_IMPACTS],
    /// The palette.
    pub mood: &'static Mood,
    /// The sun: the mood's, at the real day's bearing.
    pub sun: Sun,
    /// How strongly sea lines catch the sun's glint: the mood's, but none at night, when the
    /// sun is well down.
    pub sun_glint: f32,
    /// The moon's path of light on the sea, when the moon is up on a night run.
    pub glade: Option<Glade>,
    /// Ring waves on the sea from ocean impacts.
    pub rings: [Option<Ring>; MAX_RINGS],
    /// King waves rolling across the cove.
    pub kings: [Option<King>; MAX_KINGS],
}

/// The moon's glade: where the moon stands, as a unit vector (x right, y up, z ahead at zero
/// yaw, as [`Sun::light`]), and how strongly sea lines facing it catch its light, 0 to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glade {
    pub light: [f32; 3],
    pub strength: f32,
}

/// The spread of the sea's facets, in radians of tilt: the small waves the grid does not
/// carry, on a calm night. A vertex catches the moon by how far its normal (the grid's own
/// waves) stands from the one that would mirror the moon into the eye, in these units.
pub const GLADE_SPREAD: f32 = 0.15;
/// The moonlight a sea line in the glade takes on, as sRGB values: a cool silver of about 28%
/// luma, under the moon's own disc and the night's cap.
pub const GLADE_COLOUR: [f32; 3] = [62.0, 72.0, 80.0];
/// Past this tangent of the angle off the moon's bearing, no facet within reach mirrors it.
const GLADE_WIDE: f32 = 2.0;
/// Past this many squared spreads the glitter is under a thousandth: not worth an exp.
const GLADE_REACH: f32 = 7.0;

/// Room past the view wedge, radians, for the vertices a level walks just outside it.
const GLADE_VIEW_MARGIN: f32 = 0.5;

/// The frame's glade with the moon's horizontal direction (sine and cosine of its bearing),
/// worked out once a frame, or None when no vertex the frame walks can catch it: the glade's
/// facets lie within `atan(GLADE_WIDE)` of the moon's bearing, the vertices within the view's
/// wedge (and a margin).
fn frame_glade(frame: &TerrainFrame) -> Option<(Glade, (f32, f32))> {
    let glade = frame.glade?;
    let m = glade.light;
    let horizontal = (m[0] * m[0] + m[2] * m[2]).sqrt().max(1e-6);
    let turn = std::f32::consts::TAU;
    let off = (m[0].atan2(m[2]) - frame.sin_yaw.atan2(frame.cos_yaw)).rem_euclid(turn);
    let off = off.min(turn - off);
    let reach = frame.wedge_tan.atan() + GLADE_WIDE.atan() + GLADE_VIEW_MARGIN;
    (off <= reach).then_some((glade, (m[0] / horizontal, m[2] / horizontal)))
}

/// How brightly a sea vertex `to_vertex` from the eye (metres: x, up, z), its surface normal
/// `normal` (not unit, length `normal_len`), mirrors the glade's moon into the eye, 0 to 1.
/// `(hs, hc)`: the moon's bearing's sine and cosine, from [`frame_glade`].
#[inline(always)]
fn glitter(
    glade: &Glade,
    (hs, hc): (f32, f32),
    to_vertex: [f32; 3],
    normal: [f32; 3],
    normal_len: f32,
) -> f32 {
    let [x, up, z] = to_vertex;
    let m = glade.light;
    // Only toward the moon's bearing, and not far off it.
    let ahead = x * hs + z * hc;
    let across = x * hc - z * hs;
    if ahead <= 0.0 || across.abs() > GLADE_WIDE * ahead {
        return 0.0;
    }
    // The halfway direction between the eye's and the moon's, from the vertex.
    let inv = 1.0 / (x * x + up * up + z * z).sqrt();
    let half = [m[0] - x * inv, m[1] - up * inv, m[2] - z * inv];
    let half_len = (half[0] * half[0] + half[1] * half[1] + half[2] * half[2]).sqrt();
    let cos = (normal[0] * half[0] + normal[1] * half[1] + normal[2] * half[2])
        / (normal_len * half_len).max(1e-6);
    // 2 (1 - cos) is the tilt squared, for small tilts.
    let tilt2 = 2.0 * (1.0 - cos) / (GLADE_SPREAD * GLADE_SPREAD);
    if tilt2 < GLADE_REACH {
        (-tilt2).exp()
    } else {
        0.0
    }
}

/// The view wedge on the ground: the two half-planes inside the field of view, as normals on
/// world offsets from the camera.
#[derive(Clone, Copy, Debug, Default)]
struct Wedge {
    normals: [[f64; 2]; 2],
    camera: (f64, f64),
    /// A level's spacing over √2: world metres per grid index along x and z.
    scale: f64,
}

impl Wedge {
    /// The world indices inside the wedge along one grid axis, the other held at `fixed`:
    /// along `i` at row `k = fixed`, or along `k` at column `i = fixed`. Inclusive; empty
    /// when `lo > hi`.
    fn span(&self, fixed: i64, along_i: bool) -> (i64, i64) {
        let f = fixed as f64 * self.scale;
        let (start, step) = if along_i {
            (
                [f - self.camera.0, f - self.camera.1],
                [self.scale, -self.scale],
            )
        } else {
            (
                [f - self.camera.0, -f - self.camera.1],
                [self.scale, self.scale],
            )
        };
        let (mut lo, mut hi) = (i64::MIN / 4, i64::MAX / 4);
        for n in self.normals {
            let a = n[0] * step[0] + n[1] * step[1];
            let b = -(n[0] * start[0] + n[1] * start[1]);
            if a > 1e-12 {
                lo = lo.max((b / a).ceil() as i64);
            } else if a < -1e-12 {
                hi = hi.min((b / a).floor() as i64);
            } else if b > 0.0 {
                return (1, 0);
            }
        }
        (lo, hi)
    }
}

/// One level's store of ground and this frame's vertices.
pub struct LevelData {
    spacing: f64,
    /// How many cells the level reaches either way, its vertices a side, and its store's side.
    half: i64,
    side: usize,
    store_size: usize,
    /// The world grid index of local vertex (0, 0): the level's centre less `half` each way.
    origin: (i64, i64),
    /// The finer level's square in this level's world grid indices, inclusive, as
    /// `[i_lo, i_hi, k_lo, k_hi]`; that level draws it.
    hole: Option<[i64; 4]>,
    /// Ground height, land share and the land's cover tint ([`biome_tint`]), toroidally by
    /// world index.
    store: Vec<[f32; 6]>,
    /// The world index of the store window's first vertex, once it holds one.
    stored: Option<(i64, i64)>,
    /// Per local row, the local columns worked out this frame, `lo..hi`.
    spans: Vec<(i32, i32)>,
    height_spans: Vec<(i32, i32)>,
    pub vertices: Vec<Vertex>,
    heights: Vec<f32>,
    /// Per local row and column, the canvas rows its visible vertices span this frame.
    row_y: Vec<(f32, f32)>,
    col_y: Vec<(f32, f32)>,
    /// The camera in local grid units, for walking the level front to back.
    camera: (f64, f64),
    /// Walk rows of constant `k` (true) or columns of constant `i`, stepping by `step`.
    rows_major: bool,
    step: i64,
    wedge: Wedge,
    /// Sub-pixel top edges only where a cell touches a crest.
    crest_only: bool,
    /// The frame's palette and sun, for filling and drawing.
    mood: &'static Mood,
    /// The canvas focal length, for a ringed sea face's painted colour.
    focal: f32,
}

impl LevelData {
    fn new(spacing: f64, half: i64) -> Self {
        let side = 2 * half as usize + 1;
        Self {
            spacing,
            half,
            side,
            store_size: side + 2,
            origin: (0, 0),
            hole: None,
            store: vec![[0.0; 6]; STORE * STORE],
            stored: None,
            spans: vec![(0, 0); SIDE],
            height_spans: vec![(0, 0); STORE],
            vertices: vec![Vertex::default(); SIDE * SIDE],
            heights: vec![0.0; STORE * STORE],
            row_y: vec![EMPTY_Y; SIDE],
            col_y: vec![EMPTY_Y; SIDE],
            camera: (0.0, 0.0),
            rows_major: true,
            step: 1,
            wedge: Wedge::default(),
            crest_only: false,
            mood: &NIGHT,
            focal: 1371.0,
        }
    }

    pub fn vertex(&self, row: usize, col: usize) -> &Vertex {
        &self.vertices[row * SIDE + col]
    }

    /// A hash of every vertex in the walked spans: for telling frames apart in probes.
    #[cfg(test)]
    pub fn vertex_hash(&self) -> u64 {
        let mut h = 0u64;
        for r in 0..self.side {
            let (lo, hi) = self.spans[r];
            for c in lo as usize..hi as usize {
                let v = self.vertex(r, c);
                for f in [
                    v.sx, v.sy, v.bright, v.thin_row, v.thin_col, v.lift, v.relief,
                ] {
                    h = h.wrapping_mul(1_000_003) ^ u64::from(f.to_bits());
                }
                h = h.wrapping_mul(31) ^ u64::from(v.crest) ^ (u64::from(v.visible) << 1);
            }
        }
        h
    }

    /// Whether vertex (row, col) was worked out this frame.
    fn has(&self, row: usize, col: usize) -> bool {
        let (lo, hi) = self.spans[row];
        (lo as usize..hi as usize).contains(&col)
    }

    /// Whether the cell from vertex (row, col) to (row + 1, col + 1) was worked out.
    fn cell(&self, row: usize, col: usize) -> bool {
        row + 1 < self.side && self.has(row, col + 1) && self.has(row, col) && {
            let (lo, hi) = self.spans[row + 1];
            lo as usize <= col && col + 1 < hi as usize
        }
    }

    /// Whether vertex (row, col) lies in or on the finer level's square.
    fn in_hole(&self, row: usize, col: usize) -> bool {
        self.hole.is_some_and(|[i0, i1, k0, k1]| {
            let (i, k) = (self.origin.0 + col as i64, self.origin.1 + row as i64);
            (i0..=i1).contains(&i) && (k0..=k1).contains(&k)
        })
    }

    /// Calls `visit(row, col)` for every worked-out cell outside the hole, nearest first: a
    /// face can only hide faces visited after it. Cells are walked in lines across the axis
    /// nearer the view direction, from the camera's line outward, and each line from the
    /// camera's cell outward either way. A vertical plane through the eye crosses cells in
    /// that order, so the occlusion buffer stays exact. Lines whose vertices all lie outside
    /// canvas rows `rows.0..rows.1` are passed over whole.
    /// The walk index of the last line of cells [`Self::front_to_back`] visits that reaches
    /// canvas rows `rows.0..rows.1`, if any does.
    fn last_reaching(&self, rows: (f32, f32)) -> Option<usize> {
        let misses = |a: (f32, f32), b: (f32, f32)| a.1.max(b.1) < rows.0 || a.0.min(b.0) >= rows.1;
        let cells = self.side as i64 - 1;
        let (lines, start) = if self.rows_major {
            (
                &self.row_y,
                (self.camera.1.floor() as i64).clamp(0, cells - 1),
            )
        } else {
            (
                &self.col_y,
                (self.camera.0.floor() as i64).clamp(0, cells - 1),
            )
        };
        let (mut at, mut line, mut last) = (start, 0usize, None);
        while (0..cells).contains(&at) {
            if !misses(lines[at as usize], lines[at as usize + 1]) {
                last = Some(line);
            }
            line += 1;
            at += self.step;
        }
        last
    }

    fn front_to_back(
        &self,
        rows: (f32, f32),
        until: Option<usize>,
        mut visit: impl FnMut(usize, usize),
    ) {
        let misses = |a: (f32, f32), b: (f32, f32)| a.1.max(b.1) < rows.0 || a.0.min(b.0) >= rows.1;
        let mut line = 0usize;
        let cells = self.side as i64 - 1;
        let camera_col = (self.camera.0.floor() as i64).clamp(0, cells - 1);
        let camera_row = (self.camera.1.floor() as i64).clamp(0, cells - 1);
        let mut take = |row: i64, col: i64| {
            let (row, col) = (row as usize, col as usize);
            if self.cell(row, col) && !(self.in_hole(row, col) && self.in_hole(row + 1, col + 1)) {
                visit(row, col);
            }
        };
        if self.rows_major {
            let mut row = camera_row;
            while (0..cells).contains(&row) && until.is_none_or(|u| line <= u) {
                line += 1;
                let r = row as usize;
                if misses(self.row_y[r], self.row_y[r + 1]) {
                    row += self.step;
                    continue;
                }
                let ((a0, b0), (a1, b1)) = (self.spans[r], self.spans[r + 1]);
                let (lo, hi) = (i64::from(a0.max(a1)), i64::from(b0.min(b1)) - 1);
                for col in camera_col.max(lo)..hi {
                    take(row, col);
                }
                for col in (lo..camera_col.min(hi)).rev() {
                    take(row, col);
                }
                row += self.step;
            }
        } else {
            let mut col = camera_col;
            while (0..cells).contains(&col) && until.is_none_or(|u| line <= u) {
                line += 1;
                if misses(self.col_y[col as usize], self.col_y[col as usize + 1]) {
                    col += self.step;
                    continue;
                }
                let world = self.origin.0 + col;
                let ((a0, b0), (a1, b1)) = (
                    self.wedge.span(world, false),
                    self.wedge.span(world + 1, false),
                );
                let lo = (a0.min(a1) - self.origin.1 - INDEX_MARGIN).clamp(0, cells);
                let hi = (b0.max(b1) - self.origin.1 + INDEX_MARGIN).clamp(0, cells);
                for row in camera_row.max(lo)..hi {
                    take(row, col);
                }
                for row in (lo..camera_row.min(hi)).rev() {
                    take(row, col);
                }
                col += self.step;
            }
        }
    }
}

pub struct Terrain {
    pub levels: Vec<RwLock<LevelData>>,
    ridges: Perlin,
    rolling: Perlin,
    shore: Perlin,
    /// This run's land.
    pub relief: Relief,
    sine: Vec<f32>,
    /// `SKYFALL_CREST_ONLY=1`: sub-pixel top edges only on cells touching a crest.
    crest_only: bool,
    /// Whether the land behind the eastern beaches lies low ([`world::plain_share`]).
    plain: bool,
    /// This run's sea and the ship's course on it.
    pub sea: Sea,
}

const SINE: usize = 1024;

/// A wave's phase at `time`, wrapped to a turn so long sessions keep precision.
fn time_phase(time: f32, speed: f32) -> f32 {
    (time * speed).rem_euclid(std::f32::consts::TAU)
}

impl Terrain {
    pub fn new(seed: u64) -> Self {
        Self::with_plain(seed, false)
    }

    /// This land with `sea` and its course in place of [`TODAY`]'s.
    pub fn with_sea(mut self, sea: Sea) -> Self {
        self.sea = sea;
        self
    }

    /// The land for the run with `seed`, with a low coastal plain behind the eastern beaches
    /// when `plain`.
    pub fn with_plain(seed: u64, plain: bool) -> Self {
        let levels = (0..LEVELS)
            .map(|l| RwLock::new(LevelData::new(SPACING * (1u64 << l) as f64, HALVES[l])))
            .collect();
        Self {
            levels,
            ridges: Perlin::new(seed ^ 0x5249_4447),
            rolling: Perlin::new(seed ^ 0x524f_4c4c),
            shore: Perlin::new(seed ^ 0x5348_4f52),
            relief: Relief::new(seed),
            crest_only: std::env::var_os("SKYFALL_CREST_ONLY").is_some_and(|v| v == "1"),
            plain,
            sea: TODAY,
            sine: (0..=SINE)
                .map(|i| (i as f32 / SINE as f32 * std::f32::consts::TAU).sin())
                .collect(),
        }
    }

    /// Fills every level's store for the ship at `time`: the startup cost.
    pub fn warm(&self, time: f64) {
        let (x, z) = self.sea.ship_position(time);
        // Each level's store is independent: make them side by side.
        std::thread::scope(|scope| {
            for level in &self.levels {
                scope.spawn(move || {
                    let mut data = level.write().expect("terrain level lock");
                    let (gi, gk) = grid_position(x, z, data.spacing);
                    data.origin = (snap_even(gi) - data.half, snap_even(gk) - data.half);
                    self.generate(&mut data);
                });
            }
        });
    }

    /// Brings level `l` up to this frame: new ground into its store, then the vertices inside
    /// the view wedge.
    pub fn prepare(&self, l: usize, frame: &TerrainFrame) {
        let mut data = self.levels[l].write().expect("terrain level lock");
        let spacing = data.spacing;
        let (gi, gk) = grid_position(frame.camera_x, frame.camera_z, spacing);
        data.origin = (snap_even(gi) - data.half, snap_even(gk) - data.half);
        data.hole = (l > 0).then(|| {
            let (fi, fk) = grid_position(frame.camera_x, frame.camera_z, spacing / 2.0);
            let (ci, ck) = (snap_even(fi) / 2, snap_even(fk) / 2);
            let reach = HALVES[l - 1] / 2;
            [ci - reach, ci + reach, ck - reach, ck + reach]
        });
        self.generate(&mut data);
        data.camera = (gi - data.origin.0 as f64, gk - data.origin.1 as f64);
        let (sy, cy) = (f64::from(frame.sin_yaw), f64::from(frame.cos_yaw));
        let t = (f64::from(frame.wedge_tan).atan() + WEDGE_MARGIN)
            .min(1.5)
            .tan();
        data.wedge = Wedge {
            normals: [[t * sy - cy, t * cy + sy], [t * sy + cy, t * cy - sy]],
            camera: (frame.camera_x, frame.camera_z),
            scale: spacing * FRAC_1_SQRT_2,
        };
        // The view direction along the grid's axes.
        let (along_i, along_k) = (FRAC_1_SQRT_2 * (sy - cy), FRAC_1_SQRT_2 * (sy + cy));
        data.rows_major = along_k.abs() >= along_i.abs();
        let toward = if data.rows_major { along_k } else { along_i };
        data.step = if toward >= 0.0 { 1 } else { -1 };
        data.crest_only = self.crest_only;
        data.mood = frame.mood;
        data.focal = frame.focal;
        spans(&mut data);
        self.vertices(l, &mut data, frame);
    }

    /// Makes the ground for every vertex that came into the store's window since last time.
    fn generate(&self, data: &mut LevelData) {
        let lo = (data.origin.0 - 1, data.origin.1 - 1);
        let old = data.stored;
        let size = data.store_size as i64;
        let scale = data.spacing * FRAC_1_SQRT_2;
        let window = lo.0..lo.0 + size;
        for k in lo.1..lo.1 + size {
            let slot_k = k.rem_euclid(size) as usize * STORE;
            // A row already in the window only needs the columns that came into it.
            let (left, right) = match old {
                Some((oi, ok)) if (ok..ok + size).contains(&k) => (
                    window.start..oi.clamp(window.start, window.end),
                    (oi + size).clamp(window.start, window.end)..window.end,
                ),
                _ => (window.clone(), window.end..window.end),
            };
            for i in left.chain(right) {
                let (x, z) = (scale * (i + k) as f64, scale * (k - i) as f64);
                data.store[slot_k + i.rem_euclid(size) as usize] = self.stored(x, z, scale);
            }
        }
        data.stored = Some(lo);
    }

    /// Ground height and land share at a world point. Noise inputs are wrapped to the noise's
    /// 256-unit period in f64, so they keep their precision however far the ship sails.
    /// Ground height and land share at a world point, as the store holds them.
    pub fn ground_at(&self, x: f64, z: f64) -> [f32; 2] {
        self.ground(x, z)
    }

    fn ground(&self, x: f64, z: f64) -> [f32; 2] {
        let [height, land, _, _] = self.ground_full(x, z);
        [height, land]
    }

    /// What the store keeps for world point (x, z) on a level with grid steps of `step`
    /// metres: the ground, and its cover's tint, from its height, its slope and the way it
    /// faces (from the ground a step either way), the shore and a little noise. Worked out
    /// once as the point comes into range, not every frame.
    fn stored(&self, x: f64, z: f64, step: f64) -> [f32; 6] {
        let [height, land, inland, noise] = self.ground_full(x, z);
        let tint = if land > 0.0 {
            let at = |dx: f64, dz: f64| self.ground_full(x + dx, z + dz)[0];
            let inv = (0.5 / step) as f32;
            let (gx, gz) = (
                (at(step, 0.0) - at(-step, 0.0)) * inv,
                (at(0.0, step) - at(0.0, -step)) * inv,
            );
            let slope = gx.hypot(gz);
            // Facing south: the ground rises to the north.
            let south = gz / slope.max(1e-6) * smoothstep(0.05, 0.3, slope);
            biome_tint(&biome_weights(
                height,
                slope,
                south,
                inland,
                noise,
                &self.relief.biomes,
            ))
        } else {
            NO_TINT
        };
        [height, land, tint[0], tint[1], tint[2], tint[3]]
    }

    /// As [`Terrain::ground`], with the metres inland and a noise term for the land's cover.
    fn ground_full(&self, x: f64, z: f64) -> [f32; 4] {
        let at = |scale: f64| {
            (
                (x / scale).rem_euclid(256.0) as f32,
                (z / scale).rem_euclid(256.0) as f32,
            )
        };
        let (cx, cz) = at(300.0);
        let shore = self.shore.fbm2(cx, cz, 3, 2.0, 0.5);
        let (inland, coast) = world::inland(x, z);
        let inland = inland as f32 + SHORE_WANDER * shore;
        let shape = self.cliff_shape(x, z);
        // A gully cuts the cliff down to where a stream reaches the sea.
        let cliff = coast.cliff * (1.0 - 0.8 * shape.gully);
        // A cliff meets the water sharply; a beach shades into it.
        let land = smoothstep(-40.0 + 30.0 * cliff, 60.0 - 45.0 * cliff, inland);
        if land <= 0.0 {
            return [0.0, 0.0, inland, shore];
        }
        // Sand eases up from the water's edge; a cliff stands straight out of it.
        let beach = (0.5 + BEACH_SLOPE * inland.max(0.0)).min(BEACH_TOP);
        // The cliff top is the edge of a headland plateau, which falls away into the foothills.
        // Tall bluffs and lower stretches, sheer or sloped, some in two steps.
        let w = shape.width;
        let sheer = smoothstep(-8.0, w, inland);
        let stepped =
            0.55 * smoothstep(-8.0, 0.4 * w, inland) + 0.45 * smoothstep(0.7 * w, 1.8 * w, inland);
        let face = coast.cliff_height
            * shape.height
            * (1.0 - shape.gully)
            * (sheer + (stepped - sheer) * shape.terrace)
            * (1.0 - smoothstep(800.0, 2200.0, inland))
            * (0.85 + 0.3 * shore);
        let mut height = (beach * (1.0 - cliff) + face).max(0.5);
        // Across a coastal plain the hills and mountains fall away to low, rolling ground.
        let low = if self.plain {
            world::plain_share(world::azimuth(x, z))
        } else {
            0.0
        };
        let relief = coast.relief * (1.0 - PLAIN_DROP.0 * low);
        // Behind a beach the hills start a little way back, over the sand and the dunes.
        let back = BEACH_WIDTH * (1.0 - cliff);
        let foothills = smoothstep(FOOTHILLS_IN.0 + back, FOOTHILLS_IN.1 + back, inland)
            * (1.0 - smoothstep(FOOTHILLS_OUT.0, FOOTHILLS_OUT.1, inland));
        let mountains = smoothstep(MOUNTAINS_IN.0, MOUNTAINS_IN.1, inland)
            * (1.0 - smoothstep(MOUNTAINS_OUT.0, MOUNTAINS_OUT.1, inland));
        let prairie = smoothstep(PRAIRIE.0, PRAIRIE.1, inland);
        if foothills > 0.0 || prairie > 0.0 {
            let (px, pz) = at(1500.0);
            let rolling = self.rolling.fbm2(px + 91.0, pz - 37.0, 3, 2.0, 0.5);
            height += (1.0 - PLAIN_DROP.1 * low)
                * (foothills * FOOTHILL * (0.5 + 0.5 * relief) * (0.5 + rolling).max(0.0)
                    + prairie * (25.0 + 20.0 * rolling));
        }
        if mountains > 0.0 {
            let (rx, rz) = at(700.0);
            let (mx, mz) = at(2500.0);
            let ridge = self.ridges.ridged2(rx, rz, 5, 2.0, self.relief.rough);
            // Massifs with passes between, so the prairie shows through the gaps.
            let ranges = smoothstep(-0.15, 0.3, self.rolling.fbm2(mx, mz, 2, 2.0, 0.5));
            let rise =
                mountains * self.relief.peak * relief * ridge.powf(self.relief.sharp) * ranges;
            // Some runs step their high ground into plateaus and escarpments.
            let stepped = {
                let steps = rise / PLATEAU_STEP;
                let whole = steps.floor();
                (whole + smoothstep(0.65, 1.0, steps - whole)) * PLATEAU_STEP
            };
            height += rise + (stepped - rise) * self.relief.plateau;
        }
        [height, land, inland, shore]
    }

    /// How the cliffs run at (x, z), by noise along the coast (the bearing from the cove's
    /// centre): their height as a share of the sector's, how far in (m) the face climbs, how
    /// much it climbs in two steps, and how far a gully cuts it (0 to 1).
    fn cliff_shape(&self, x: f64, z: f64) -> CliffShape {
        let along = (world::azimuth(x, z) * CLIFF_ALONG).rem_euclid(256.0) as f32;
        let n = |dy: f32, octaves: u32| self.shore.fbm2(along, dy, octaves, 2.0, 0.5);
        let height = (0.8 + 0.75 * n(17.3, 2)).clamp(0.2, 1.3);
        let width = 22.0 + 75.0 * smoothstep(0.05, 0.55, n(43.9, 2));
        let terrace = smoothstep(0.15, 0.5, n(71.1, 1));
        let ridge = self.ridges.ridged2(along * 2.3, 91.7, 2, 2.0, 0.5);
        let gully = smoothstep(0.82, 0.95, ridge);
        CliffShape {
            height,
            width,
            terrace,
            gully,
        }
    }

    /// sin from the table. Truncation stands in for floor: no libm call on CPUs without SSE4.1.
    fn sin(&self, phase: f32) -> f32 {
        let turns = phase * (1.0 / std::f32::consts::TAU);
        let whole = turns as i32 - i32::from(turns < 0.0);
        let t = (turns - whole as f32).clamp(0.0, 1.0) * SINE as f32;
        let i = (t as usize).min(SINE - 1);
        let f = t - i as f32;
        self.sine[i] + (self.sine[(i + 1).min(SINE)] - self.sine[i]) * f
    }

    fn vertices(&self, l: usize, data: &mut LevelData, frame: &TerrainFrame) {
        let spacing = data.spacing;
        let s = spacing as f32;
        let scale = spacing * FRAC_1_SQRT_2;
        let (oi, ok) = data.origin;
        let size = data.store_size as i64;
        let time = frame.time as f32;
        let wave_amp = self.sea.height * (1.0 - smoothstep(16.0, 48.0, s));
        let rings_on = s <= RING_SPACING && frame.rings.iter().any(Option::is_some);
        let kings_on = s <= RING_SPACING && frame.kings.iter().any(Option::is_some);
        // The coarsest ringed level carries a little less, so the rings fade out with distance
        // rather than end.
        let ring_share = if s > RING_SPACING / 2.0 {
            RING_COARSE_SHARE
        } else {
            1.0
        };
        let flat = flat_relief(frame.mood);
        let sun_h = frame.sun.azimuth.sin_cos();
        // The same for every vertex this frame: each wave's phase in time and at the camera,
        // in f64 and wrapped to a turn; vertices add their offsets from the camera.
        let waves = self.sea.waves;
        let wave_time = waves.map(|(_, _, speed)| time_phase(time, speed));
        let wave_base = waves.map(|(kx, kz, _)| {
            (frame.camera_x * f64::from(kx) + frame.camera_z * f64::from(kz)).rem_euclid(TAU) as f32
        });
        let shimmer_base = (frame.camera_x * 0.05 + frame.camera_z * 0.04).rem_euclid(TAU) as f32;
        let shimmer_time = time_phase(time, 0.6);
        let offset = |i: i64, k: i64| -> (f32, f32) {
            (
                (scale * (i + k) as f64 - frame.camera_x) as f32,
                (scale * (k - i) as f64 - frame.camera_z) as f32,
            )
        };
        for hr in 0..data.store_size {
            let (lo, hi) = data.height_spans[hr];
            let k = ok - 1 + hr as i64;
            let slot_k = k.rem_euclid(size) as usize * STORE;
            for hc in lo as usize..hi as usize {
                let i = oi - 1 + hc as i64;
                let [ground, land, ..] = data.store[slot_k + i.rem_euclid(size) as usize];
                let wave = if wave_amp > 0.0 && land < 1.0 {
                    let (x, z) = offset(i, k);
                    wave_amp
                        * (0..waves.len())
                            .map(|w| {
                                let (kx, kz, _) = waves[w];
                                self.sea.weights[w]
                                    * self.sin(kx * x + kz * z + wave_base[w] - wave_time[w])
                            })
                            .sum::<f32>()
                } else {
                    0.0
                };
                // Ring waves, on levels fine enough to carry their crests.
                // King waves, on the same levels.
                let wave = if kings_on && land < 1.0 {
                    let (wx, wz) = (scale * (i + k) as f64, scale * (k - i) as f64);
                    wave + frame
                        .kings
                        .iter()
                        .flatten()
                        .map(|king| king.height_at(wx, wz, frame.time))
                        .sum::<f32>()
                } else {
                    wave
                };
                let wave = if rings_on && land < 1.0 {
                    let (wx, wz) = (scale * (i + k) as f64, scale * (k - i) as f64);
                    wave + ring_share
                        * frame
                            .rings
                            .iter()
                            .flatten()
                            .map(|ring| ring_height(ring, wx, wz, frame.time))
                            .sum::<f32>()
                } else {
                    wave
                };
                data.heights[hr * STORE + hc] = wave + (ground - wave) * land;
            }
        }
        let light = frame.sun.light();
        let glade = frame_glade(frame);
        let last_level = l + 1 == LEVELS;
        let morph_range = (0.72 * data.half as f32, 0.9 * data.half as f32);
        let sun_tan = (frame.sun.azimuth - frame.sin_yaw.atan2(frame.cos_yaw)).tan();
        let inv_2s = 1.0 / (2.0 * s);
        let c = std::f32::consts::FRAC_1_SQRT_2;
        let (camera_col, camera_row) = data.camera;
        data.row_y.fill(EMPTY_Y);
        data.col_y.fill(EMPTY_Y);
        for r in 0..data.side {
            let (lo, hi) = data.spans[r];
            if lo >= hi {
                continue;
            }
            let k = ok + r as i64;
            let odd_k = k & 1 == 1;
            let hr = r + 1;
            let slot_k = k.rem_euclid(size) as usize * STORE;
            let dk = (r as f64 - camera_row).abs() as f32;
            // Columns deep inside the hole, in local indices: nothing reads them.
            let deep = match data.hole {
                Some([i0, i1, k0, k1]) if k > k0 + 1 && k < k1 - 1 => {
                    ((i0 + 2 - oi).max(0) as usize, (i1 - 1 - oi).max(0) as usize)
                }
                _ => (0, 0),
            };
            let cols = lo as usize..hi as usize;
            let (left, right) = (
                cols.start..deep.0.clamp(cols.start, cols.end),
                deep.1
                    .clamp(cols.start, cols.end)
                    .max(deep.0.clamp(cols.start, cols.end))..cols.end,
            );
            for col in left.chain(right) {
                let i = oi + col as i64;
                let hc = col + 1;
                let h = |rr: usize, cc: usize| data.heights[rr * STORE + cc];
                let mut y = h(hr, hc);
                let odd_i = i & 1 == 1;
                let morph = if last_level {
                    0.0
                } else {
                    let cheb = dk.max((col as f64 - camera_col).abs() as f32);
                    smoothstep(morph_range.0, morph_range.1, cheb)
                };
                if morph > 0.0 && (odd_k || odd_i) {
                    let target = match (odd_k, odd_i) {
                        (true, true) => {
                            (h(hr - 1, hc - 1)
                                + h(hr - 1, hc + 1)
                                + h(hr + 1, hc - 1)
                                + h(hr + 1, hc + 1))
                                / 4.0
                        }
                        (true, false) => (h(hr - 1, hc) + h(hr + 1, hc)) / 2.0,
                        _ => (h(hr, hc - 1) + h(hr, hc + 1)) / 2.0,
                    };
                    y += (target - y) * morph;
                }
                // The slope along each grid axis, turned into world x and z.
                let gi = (h(hr, hc + 1) - h(hr, hc - 1)) * inv_2s;
                let gk = (h(hr + 1, hc) - h(hr - 1, hc)) * inv_2s;
                let n = [-(gi + gk) * c, 1.0, -(gk - gi) * c];
                let len = (n[0] * n[0] + 1.0 + n[2] * n[2]).sqrt();
                let facing = (n[0] * light[0] + n[1] * light[1] + n[2] * light[2]) / len;
                let lit = ((facing + WRAP) / (1.0 + WRAP)).max(0.0);
                let shade = smoothstep(0.2, 0.65, lit);
                let [_, land, t0, t1, t2, t3] = data.store[slot_k + i.rem_euclid(size) as usize];
                let tint = [t0, t1, t2, t3];
                let (x, z) = offset(i, k);
                let xc = x * frame.cos_yaw - z * frame.sin_yaw;
                let zc = x * frame.sin_yaw + z * frame.cos_yaw;
                // Through the pitch: depth along the view, and rise across it.
                let up = y - frame.camera_height;
                let along = up * frame.sin_pitch + zc * frame.cos_pitch;
                let rise = up * frame.cos_pitch - zc * frame.sin_pitch;
                let visible = along > 1.0;
                let inv = 1.0 / along.max(1.0);
                let distance = along.max(1.0);
                let mut bright = line_bright(distance, shade);
                if land < 1.0 && frame.sun_glint > 0.0 {
                    // A gentle glint where the sun's reflection lies, shimmering with the
                    // waves rather than flickering.
                    let off = (xc * inv - sun_tan) / 0.08;
                    // Three widths out the glint is under a thousandth: not worth an exp.
                    if off.abs() < 3.0 {
                        let toward = (-off * off).exp();
                        let shimmer =
                            0.5 + 0.5 * self.sin(x * 0.05 + z * 0.04 + shimmer_base - shimmer_time);
                        bright += frame.sun_glint * toward * shimmer * (1.0 - land);
                    }
                }
                // The moon's glade: the facets that mirror it into the eye, by the waves' own
                // tilt, so it breaks up and moves with them. Its lines brighten and take on
                // the moon's silver.
                let mut glade_share = 0.0;
                if land < 1.0
                    && visible
                    && let Some((glade, facing)) = &glade
                {
                    let shine = glitter(glade, *facing, [x, up, z], n, len);
                    if shine > 0.0 {
                        let shimmer =
                            0.5 + 0.5 * self.sin(x * 0.05 + z * 0.04 + shimmer_base - shimmer_time);
                        glade_share = (glade.strength * shine * shimmer * (1.0 - land)).min(1.0);
                        bright += glade_share;
                    }
                }
                let lift = frame
                    .impacts
                    .iter()
                    .flatten()
                    .map(|impact| {
                        let (wx, wz) = (scale * (i + k) as f64, scale * (k - i) as f64);
                        shock_lift(impact, frame.time, wx, wz)
                    })
                    .fold(0.0f32, f32::max);
                // Ring-wave crests on the sea catch the light too, by their height, and their
                // faces are shaded by the ring: crests and slopes towards the sun lit, troughs
                // dark.
                let (lift, relief, ringed) = if (rings_on || kings_on) && land < 1.0 {
                    let (wx, wz) = (scale * (i + k) as f64, scale * (k - i) as f64);
                    // King waves shade the water as rings do, but take no glow.
                    let (king, kx, kz) = if kings_on {
                        frame.kings.iter().flatten().fold(
                            (0.0f32, 0.0f32, 0.0f32),
                            |(h, x, z), w| {
                                let (dh, dx, dz) = w.slope_at(wx, wz, frame.time);
                                (h + dh, x + dx, z + dz)
                            },
                        )
                    } else {
                        (0.0, 0.0, 0.0)
                    };
                    let (crest, gx, gz) = frame.rings.iter().flatten().fold(
                        (0.0f32, 0.0f32, 0.0f32),
                        |(h, x, z), ring| {
                            let (dh, dx, dz) = ring_slope(ring, wx, wz, frame.time);
                            (h + dh, x + dx, z + dz)
                        },
                    );
                    let (crest, gx, gz) = (crest * ring_share, gx * ring_share, gz * ring_share);
                    // Rings fill their faces wherever they move the sea; a king wave only where its
                    // crest stands, not down its long flanks.
                    let ring_moved = crest.abs() > RINGED.0 || gx.abs().max(gz.abs()) > RINGED.1;
                    let (all, gx, gz) = (crest + king, gx + kx, gz + kz);
                    let ringed = land == 0.0 && (ring_moved || king > KING_FILL);
                    let relief = if ringed {
                        (flat + RING_SHADE * all / RING_GLOW_HEIGHT
                            - RING_TILT * (gx * sun_h.0 + gz * sun_h.1))
                            .clamp(0.0, 1.0)
                    } else {
                        shade
                    };
                    (
                        lift.max((crest / RING_GLOW_HEIGHT).clamp(0.0, 1.0) * (1.0 - land)),
                        relief,
                        ringed,
                    )
                } else {
                    (lift, shade, false)
                };
                let sy = frame.cy - frame.focal * rise * inv;
                if visible {
                    let widen =
                        |range: &mut (f32, f32)| *range = (range.0.min(sy), range.1.max(sy));
                    widen(&mut data.row_y[r]);
                    widen(&mut data.col_y[col]);
                }
                data.vertices[r * SIDE + col] = Vertex {
                    sx: frame.cx + frame.focal * xc * inv,
                    sy,
                    depth: distance,
                    bright: bright.clamp(0.0, 1.0),
                    land,
                    morph,
                    lift,
                    thin_row: 1.0,
                    thin_col: 1.0,
                    relief,
                    visible,
                    crest: true,
                    ringed,
                    tint,
                    glade: glade_share,
                };
            }
        }
        // Crests: the next vertex away from the eye, along the walk, is not higher on screen.
        if data.crest_only {
            for r in 0..data.side {
                let (lo, hi) = data.spans[r];
                for col in lo as usize..hi as usize {
                    let (nr, nc) = if data.rows_major {
                        (r as i64 + data.step, col as i64)
                    } else {
                        (r as i64, col as i64 + data.step)
                    };
                    let inside = (0..data.side as i64).contains(&nr)
                        && (0..data.side as i64).contains(&nc)
                        && data.has(nr as usize, nc as usize);
                    let crest = !inside || {
                        let (v, next) = (
                            data.vertices[r * SIDE + col],
                            data.vertices[nr as usize * SIDE + nc as usize],
                        );
                        !next.visible || next.sy >= v.sy
                    };
                    data.vertices[r * SIDE + col].crest = crest;
                }
            }
        }
        // Thin crowded lines: a line fades as the next line parallel to it comes within a few
        // pixels on screen. The gap is the cell's screen area over the line's length.
        let thin = |gap: f32| smoothstep(THIN_GAP.0, THIN_GAP.1, gap);
        for r in 0..data.side {
            let (lo, hi) = data.spans[r];
            if hi - lo < 2 {
                continue;
            }
            let next_r = if r + 1 < data.side && data.has(r + 1, lo as usize) {
                Some(r + 1)
            } else {
                r.checked_sub(1)
            };
            for col in lo as usize..hi as usize {
                let next_c = if col + 1 < hi as usize {
                    col + 1
                } else {
                    col - 1
                };
                let row_ok = |rr: usize| data.has(rr, col);
                let nr = match next_r {
                    Some(nr) if row_ok(nr) => nr,
                    _ if r + 1 < data.side && row_ok(r + 1) => r + 1,
                    _ if r > 0 && row_ok(r - 1) => r - 1,
                    _ => continue,
                };
                let v = data.vertices[r * SIDE + col];
                let beside = data.vertices[r * SIDE + next_c];
                let below = data.vertices[nr * SIDE + col];
                let e = (beside.sx - v.sx, beside.sy - v.sy);
                let w = (below.sx - v.sx, below.sy - v.sy);
                let area = (e.0 * w.1 - e.1 * w.0).abs();
                let along_i = (e.0 * e.0 + e.1 * e.1).sqrt().max(1e-3);
                let along_k = (w.0 * w.0 + w.1 * w.1).sqrt().max(1e-3);
                let out = &mut data.vertices[r * SIDE + col];
                out.thin_row = thin(area / along_i);
                out.thin_col = thin(area / along_k);
            }
        }
    }
}

/// This frame's spans: per row, the columns inside the view wedge and a margin; per height row,
/// the columns its own and its neighbouring rows' vertices need.
fn spans(data: &mut LevelData) {
    let (oi, ok) = data.origin;
    let side = data.side as i64;
    for r in 0..data.side {
        let (lo, hi) = data.wedge.span(ok + r as i64, true);
        let lo = (lo.max(i64::MIN / 8) - oi - INDEX_MARGIN).clamp(0, side);
        let hi = (hi.min(i64::MAX / 8) - oi + INDEX_MARGIN + 1).clamp(0, side);
        data.spans[r] = (lo as i32, hi.max(lo) as i32);
    }
    // Height row `hr` is vertex row `hr - 1`, and vertex rows `hr - 2 ..= hr` need it; height
    // column `c + 1` is vertex column `c`, and each vertex needs one column either side.
    for hr in 0..data.store_size {
        let (mut lo, mut hi) = (i32::MAX, i32::MIN);
        for r in (hr as i64 - 2).max(0)..=(hr as i64).min(side - 1) {
            let (a, b) = data.spans[r as usize];
            if a < b {
                lo = lo.min(a);
                hi = hi.max(b);
            }
        }
        data.height_spans[hr] = if lo < hi {
            (lo, (hi + 2).min(data.store_size as i32))
        } else {
            (0, 0)
        };
    }
}
/// The relief of a flat sea under the sun.
fn flat_relief(mood: &Mood) -> f32 {
    let shade = (mood.sun.light()[1].max(0.0) * 6.0).min(1.0);
    shade * shade.sqrt()
}

/// How much haze lies over ground at `distance` metres along the view.
fn haze(distance: f32, mood: &Mood) -> f32 {
    mood.haze_strength * (1.0 - (-distance / 7000.0).exp())
}

/// Line brightness at `distance` metres along the view, before glints and fading.
fn line_bright(distance: f32, shade: f32) -> f32 {
    (0.9 - 0.45 * smoothstep(150.0, 9000.0, distance))
        * (1.0 - 0.85 * smoothstep(6000.0, 26000.0, distance))
        * (0.75 + 0.25 * shade)
}

/// Open sea's colour at row `y` below the horizon, in a resolution `canvas_scale` times coarser
/// than the canvas with focal length `focal`: a flat sea face at the distance the row looks
/// to, under the average ink of the grid lines that thinning took away there. Far off, the
/// grid's two families run nearly level, closer together on screen than lines are drawn.
pub fn sea_colour(y: f32, horizon: f32, focal: f32, canvas_scale: f32, mood: &Mood) -> [f32; 3] {
    let distance = focal * CAMERA_HEIGHT / (y - horizon).max(1e-3);
    sea_face(distance, focal * canvas_scale, flat_relief(mood), mood)
}

/// Open sea's colour `distance` metres out, as [`sea_colour`] paints it, for a canvas with
/// focal length `focal`, lit in `relief`: a ring wave's faces are filled with it.
pub fn sea_face(distance: f32, focal: f32, relief: f32, mood: &Mood) -> [f32; 3] {
    let base = face_colour(relief, 0.0, haze(distance, mood), NO_TINT, mood);
    // The level whose square reaches this far along the view's diagonal, and its spacing.
    let reach = f64::from(distance) * FRAC_1_SQRT_2;
    let spacing = (0..LEVELS)
        .map(|l| SPACING * (1u64 << l) as f64)
        .zip(HALVES)
        .find(|&(s, half)| s * half as f64 >= reach)
        .map_or(SPACING * (1u64 << (LEVELS - 1)) as f64, |(s, _)| s) as f32;
    // On-screen gap between neighbouring lines of a family, in canvas pixels.
    let gap = focal * CAMERA_HEIGHT * spacing * std::f32::consts::SQRT_2 / (distance * distance);
    let removed = 1.0 - smoothstep(THIN_GAP.0, THIN_GAP.1, gap);
    let ink = (2.0 / gap.max(1e-3)).min(mood.sheen) * removed;
    let flat_shade = (mood.sun.light()[1].max(0.0) * 6.0).min(1.0);
    let line = line_colour(line_bright(distance, flat_shade), 0.0, 0.0, NO_TINT, mood);
    std::array::from_fn(|i| base[i] + (line[i] - base[i]) * ink)
}

/// A filled face's colour as sRGB values: dark, lit in relief by the sun, hazed with distance.
/// `relief` is the shade curved by [`Vertex::relief`], `haze` from [`haze`].
pub fn face_colour(relief: f32, land: f32, haze: f32, tint: [f32; 4], mood: &Mood) -> [f32; 3] {
    let lift = relief;
    let mix = |dark: u32, lit: u32| -> [f32; 3] {
        let (a, b) = (hex(dark), hex(lit));
        std::array::from_fn(|i| a[i] + (b[i] - a[i]) * lift)
    };
    let (sea, ground) = (
        mix(mood.ocean_dark, mood.ocean_lit),
        tinted(mix(mood.land_dark, mood.land_lit), tint),
    );
    let haze_colour = hex(mood.haze);
    std::array::from_fn(|i| {
        let c = sea[i] + (ground[i] - sea[i]) * land;
        c + (haze_colour[i] - c) * haze
    })
}

/// A wireframe line's colour as sRGB values at brightness `bright`.
pub fn line_colour(bright: f32, land: f32, lift: f32, tint: [f32; 4], mood: &Mood) -> [f32; 3] {
    let faint: [f32; 3] = std::array::from_fn(|i| 1.0 + (tint[i] - 1.0) * LINE_TINT);
    let (sea, ground) = (
        gradient(mood.ocean_lines, bright),
        tinted(
            gradient(mood.land_lines, bright),
            [faint[0], faint[1], faint[2], 1.0],
        ),
    );
    let pulse = hex(mood.pulse);
    let k = (lift * PULSE_STRENGTH).clamp(0.0, PULSE_STRENGTH);
    std::array::from_fn(|i| {
        let c = sea[i] + (ground[i] - sea[i]) * land;
        c + (pulse[i] - c) * k
    })
}

/// A face colour packed for the half-resolution terrain buffer: sRGB values times 8 in the
/// low three bytes, so dark shades keep eighth-of-a-step precision until the dither.
pub fn pack(colour: [f32; 3], scale: f32) -> u32 {
    // Adding a half and truncating rounds these non-negative values without a libm call.
    let q = |c: f32| (c * scale + 0.5).clamp(0.0, 255.0) as u32;
    q(colour[0]) << 16 | q(colour[1]) << 8 | q(colour[2])
}

pub fn unpack(packed: u32, scale: f32) -> [f32; 3] {
    let inv = 1.0 / scale;
    [
        ((packed >> 16) & 0xff) as f32 * inv,
        ((packed >> 8) & 0xff) as f32 * inv,
        (packed & 0xff) as f32 * inv,
    ]
}

/// Whether a line point at `distance` metres shows over the face whose depth code is `face`:
/// lines lie on their own faces, and a nearer face hides them.
pub fn line_shows(face: u16, distance: f32) -> bool {
    face == SKY || distance * 0.5 <= f32::from(face) * 1.15 + 6.0
}

/// No terrain at this half-resolution pixel.
pub const SKY: u16 = u16::MAX;

/// A depth for the terrain buffer: two metres a step.
pub fn depth_code(depth: f32) -> u16 {
    (depth * 0.5).clamp(0.0, 65534.0) as u16
}

/// A band of the half-resolution terrain buffer: depth and packed colour for rows
/// `first_row..first_row + rows`.
pub struct FillBand<'a> {
    pub depth: &'a mut [u16],
    pub colour: &'a mut [u32],
    pub width: usize,
    pub first_row: usize,
    pub rows: usize,
}

/// Fills every visible face into the band, nearest first: nearer faces claim each column's
/// lower rows, and farther faces only show above them, so every ground pixel is written once
/// and hidden faces are skipped. Vertex positions are full-resolution; the band is half.
pub fn fill(levels: &[&LevelData], band: &mut FillBand) {
    band.depth.fill(SKY);
    band.colour.fill(0);
    // Occlusion runs over fixed strips of rows, each from its own top, whatever the bands: it
    // takes a nearer face's top as covering everything below in its column, which the unfilled
    // sea can make untrue, so a pixel came out by where its band began, and frames changed
    // with the cuts. A band fills each strip it touches from the strip's top, rows above its
    // own occluding but not written.
    let end = band.first_row + band.rows;
    let mut strip = band.first_row / FILL_STRIP * FILL_STRIP;
    while strip < end {
        let rows = (strip, strip + FILL_STRIP);
        let mut occlusion = Occlusion::new(band.width, rows.1);
        // Past the last line of cells reaching the band's own rows, cells can neither draw in
        // it nor hide anything that does: the walk stops there.
        let own = (band.first_row as f32 * 2.0, rows.1.min(end) as f32 * 2.0);
        let Some(last) = levels.iter().rposition(|d| d.last_reaching(own).is_some()) else {
            break;
        };
        // Inner levels first: a ray from the eye leaves each square for good.
        for (l, data) in levels[..=last].iter().enumerate() {
            let canvas_rows = (rows.0 as f32 * 2.0, rows.1 as f32 * 2.0);
            let until = if l == last {
                data.last_reaching(own)
            } else {
                None
            };
            data.front_to_back(canvas_rows, until, |r, c| {
                cell(data, r, c, band, &mut occlusion, rows);
            });
        }
        strip = rows.1;
    }
}

/// The terrain fill's strips of half-resolution rows: see [`fill`]. One strip from the frame's
/// top: every band replays the faces above it, as one band does. Strips of 64 to 256 rows
/// were as deterministic and cost the same (the fill about a quarter more, measured).
const FILL_STRIP: usize = 1 << 15;

/// Fills one cell's two triangles, then lets it hide what lies beyond it.
fn cell(
    data: &LevelData,
    r: usize,
    c: usize,
    band: &mut FillBand,
    occlusion: &mut Occlusion,
    strip: (usize, usize),
) {
    let q = [
        data.vertex(r, c),
        data.vertex(r, c + 1),
        data.vertex(r + 1, c + 1),
        data.vertex(r + 1, c),
    ];
    if !q.iter().all(|v| v.visible) {
        return;
    }
    // Compose paints open sea, as a flat sea face would look: the waves' relief on near faces
    // changed the frame by at most 3 levels, and filling it was a third of the fill's work.
    // Where a ring wave passes, the sea is filled, shaded by the ring.
    if q.iter().all(|v| v.land == 0.0 && !v.ringed) {
        return;
    }
    let (top, bottom) = (
        strip.0 as f32,
        strip.1.min(band.first_row + band.rows) as f32,
    );
    let ys = q.map(|v| v.sy * 0.5);
    let (ymin, ymax) = ys
        .iter()
        .fold((f32::MAX, f32::MIN), |(lo, hi), &y| (lo.min(y), hi.max(y)));
    if ymax < top || ymin >= bottom {
        return;
    }
    let xs = q.map(|v| v.sx * 0.5);
    let (xmin, xmax) = xs
        .iter()
        .fold((f32::MAX, f32::MIN), |(lo, hi), &x| (lo.min(x), hi.max(x)));
    if xmax < 0.0 || xmin >= band.width as f32 {
        return;
    }
    // Covered above the band is covered: see `face`.
    if occlusion.hides(xmin, xmax, ymin.max(band.first_row as f32 - 1.0)) {
        return;
    }
    let p = [0, 1, 2, 3].map(|i| (xs[i], ys[i]));
    // Wholly above the band, a cell only occludes: no colour or depth to work out.
    if ymax < band.first_row as f32 {
        face(band, occlusion, [p[0], p[1], p[2]], 0, 0, false, strip);
        face(band, occlusion, [p[0], p[2], p[3]], 0, 0, false, strip);
        occlusion.commit();
        return;
    }
    let avg = |f: fn(&Vertex) -> f32| q.iter().map(|v| f(v)).sum::<f32>() / 4.0;
    let mood = data.mood;
    let colour = pack(
        if q.iter().all(|v| v.land == 0.0) {
            sea_face(avg(|v| v.depth), data.focal, avg(|v| v.relief), mood)
        } else {
            face_colour(
                avg(|v| v.relief),
                avg(|v| v.land),
                haze(avg(|v| v.depth), mood),
                std::array::from_fn(|i| q.iter().map(|v| v.tint[i]).sum::<f32>() / 4.0),
                mood,
            )
        },
        mood.face_scale(),
    );
    let code = depth_code(avg(|v| v.depth));
    let edges = !data.crest_only || q.iter().any(|v| v.crest);
    face(
        band,
        occlusion,
        [p[0], p[1], p[2]],
        code,
        colour,
        edges,
        strip,
    );
    face(
        band,
        occlusion,
        [p[0], p[2], p[3]],
        code,
        colour,
        edges,
        strip,
    );
    occlusion.commit();
}

/// Columns the occlusion buffer tracks; wider bands draw their extra columns unoccluded.
const OCCLUSION_COLUMNS: usize = 4096;
const TILE: usize = 16;

/// Per column, the first row from which nearer faces have covered everything below: a farther
/// face can only show above it. Updates collect in `next` and apply once a grid row is done,
/// so a face never hides its own lower rows.
struct Occlusion {
    covered: [u16; OCCLUSION_COLUMNS],
    next: [u16; OCCLUSION_COLUMNS],
    /// The highest `covered` row in each run of `TILE` columns, for skipping hidden faces.
    tiles: [u16; OCCLUSION_COLUMNS / TILE],
    width: usize,
    /// The band's full width; columns past `width` are never covered.
    band_width: usize,
    touched: (usize, usize),
}

impl Occlusion {
    fn new(width: usize, bottom: usize) -> Self {
        let bottom = bottom.min(u16::MAX as usize) as u16;
        Self {
            covered: [bottom; OCCLUSION_COLUMNS],
            next: [bottom; OCCLUSION_COLUMNS],
            tiles: [bottom; OCCLUSION_COLUMNS / TILE],
            width: width.min(OCCLUSION_COLUMNS),
            band_width: width,
            touched: (usize::MAX, 0),
        }
    }

    /// Notes that columns `lo..hi` may have new covered rows, for the next commit.
    fn touch(&mut self, lo: usize, hi: usize) {
        let hi = hi.min(self.width);
        if lo < hi {
            self.touched = (self.touched.0.min(lo), self.touched.1.max(hi));
        }
    }

    /// Whether everything a face spanning columns `xmin..xmax` from row `ymin` down would
    /// touch is already covered.
    fn hides(&self, xmin: f32, xmax: f32, ymin: f32) -> bool {
        self.tile_range(xmin, xmax)
            .is_some_and(|tiles| self.covers(tiles, floor(ymin).max(0) as u16))
    }

    /// The tiles under canvas columns `xmin..=xmax`, clamped to the band; none when the span
    /// reaches columns the buffer does not track, which nothing ever covers.
    fn tile_range(&self, xmin: f32, xmax: f32) -> Option<(usize, usize)> {
        if xmax >= self.width as f32 && self.band_width > self.width {
            return None;
        }
        let last = self.width.checked_sub(1)?;
        let (lo, hi) = (xmin.max(0.0) as usize, (xmax.max(0.0) as usize).min(last));
        Some((lo.min(last) / TILE, hi / TILE))
    }

    /// Whether nearer faces cover everything from row `y` down in these tiles.
    fn covers(&self, (t0, t1): (usize, usize), y: u16) -> bool {
        self.tiles[t0..=t1].iter().all(|&covered| covered <= y)
    }

    fn commit(&mut self) {
        let (lo, hi) = self.touched;
        if lo >= hi {
            return;
        }
        self.covered[lo..hi].copy_from_slice(&self.next[lo..hi]);
        for tile in lo / TILE..=(hi - 1) / TILE {
            let span = tile * TILE..((tile + 1) * TILE).min(self.width);
            self.tiles[tile] = self.covered[span].iter().copied().max().unwrap_or(0);
        }
        self.touched = (usize::MAX, 0);
    }
}

/// The columns `start..end` whose centres lie inside a triangle at height `y`.
#[cfg(test)]
fn span_at(p: &[(f32, f32); 3], y: f32, width: i64) -> (i64, i64) {
    let (mut xl, mut xr) = (f32::MAX, f32::MIN);
    for e in 0..3 {
        let (a, b) = (p[e], p[(e + 1) % 3]);
        if (a.1 <= y && b.1 > y) || (b.1 <= y && a.1 > y) {
            let x = a.0 + (y - a.1) / (b.1 - a.1) * (b.0 - a.0);
            xl = xl.min(x);
            xr = xr.max(x);
        }
    }
    if xr < xl {
        return (0, 0);
    }
    (
        ceil(xl - 0.5).clamp(0, width),
        ceil(xr - 0.5).clamp(0, width),
    )
}

/// Fills a triangle into an empty terrain buffer: [`face`] with nothing nearer.
#[cfg(test)]
fn triangle(band: &mut FillBand, p: [(f32, f32); 3], depth: u16, colour: u32) {
    let mut occlusion = Occlusion::new(band.width, band.first_row + band.rows);
    let rows = (band.first_row, band.first_row + band.rows);
    face(band, &mut occlusion, p, depth, colour, true, rows);
}

/// A triangle's edges with their slopes worked out once: for crossing rows, each edge's end
/// rows, starting column and columns per row; for crossing columns, its end columns, starting
/// row and rows per column. An edge that never crosses gets a slope of zero.
struct Edges {
    rows: [(f32, f32, f32, f32); 3],
    cols: [(f32, f32, f32, f32); 3],
}

impl Edges {
    fn new(p: &[(f32, f32); 3]) -> Self {
        let edge = |e: usize| (p[e], p[(e + 1) % 3]);
        Self {
            rows: std::array::from_fn(|e| {
                let (a, b) = edge(e);
                let slope = if b.1 != a.1 {
                    (b.0 - a.0) / (b.1 - a.1)
                } else {
                    0.0
                };
                (a.1, b.1, a.0, slope)
            }),
            cols: std::array::from_fn(|e| {
                let (a, b) = edge(e);
                let slope = if b.0 != a.0 {
                    (b.1 - a.1) / (b.0 - a.0)
                } else {
                    0.0
                };
                (a.0, b.0, a.1, slope)
            }),
        }
    }

    /// As [`span_at`]: the columns `start..end` whose centres lie inside at height `y`.
    fn span(&self, y: f32, width: i64) -> (i64, i64) {
        let (mut xl, mut xr) = (f32::MAX, f32::MIN);
        for &(ya, yb, xa, slope) in &self.rows {
            if (ya <= y && yb > y) || (yb <= y && ya > y) {
                let x = xa + (y - ya) * slope;
                xl = xl.min(x);
                xr = xr.max(x);
            }
        }
        if xr < xl {
            return (0, 0);
        }
        (
            ceil(xl - 0.5).clamp(0, width),
            ceil(xr - 0.5).clamp(0, width),
        )
    }

    /// As [`top_at`]: where column centre `xc` first meets the triangle, from the top.
    fn top(&self, xc: f32) -> f32 {
        let mut top = f32::MAX;
        for &(xa, xb, ya, slope) in &self.cols {
            if (xa <= xc && xb > xc) || (xb <= xc && xa > xc) {
                top = top.min(ya + (xc - xa) * slope);
            }
        }
        top
    }
}

/// Fills a triangle row by row, behind whatever nearer faces have drawn. A pixel whose column
/// meets the triangle at or above the row's top is solid; one whose column meets it within
/// the row takes the covered share of the row, so silhouettes move by fractions of a pixel.
/// Bottom edges count as full: a nearer face, drawn before, already covers them. Without
/// `edges`, only pixels whose top the triangle covers are drawn. Rows of `strip` above the
/// band's own occlude without being written.
#[allow(clippy::too_many_arguments)]
fn face(
    band: &mut FillBand,
    occlusion: &mut Occlusion,
    p: [(f32, f32); 3],
    depth: u16,
    colour: u32,
    edges: bool,
    strip: (usize, usize),
) {
    let ymin = p.iter().map(|v| v.1).fold(f32::MAX, f32::min);
    let ymax = p.iter().map(|v| v.1).fold(f32::MIN, f32::max);
    let end = (band.first_row + band.rows).min(strip.1);
    let first = floor(ymin).max(strip.0 as i64);
    let last = floor(ymax).min(end as i64 - 1);
    if first > last {
        return;
    }
    let crossings = Edges::new(&p);
    let width = band.width as i64;
    let tracked = occlusion.width;
    let xmin = p.iter().map(|v| v.0).fold(f32::MAX, f32::min);
    let xmax = p.iter().map(|v| v.0).fold(f32::MIN, f32::max);
    let tiles = occlusion.tile_range(xmin, xmax);
    // The upper hull runs from the leftmost vertex to the rightmost, and dips lowest at one of
    // them: below that, every column meets the triangle above the row.
    let side_y = |x: f32| p.iter().find(|v| v.0 == x).map_or(ymax, |v| v.1);
    let partial_until = side_y(xmin).max(side_y(xmax));
    // Rows above the band only occlude, and a column covered anywhere above the band hides the
    // same band pixels however high: they all record the row just above the band, and a face's
    // spans there merge into runs of columns, written once.
    let mut first = first;
    if (first as usize) < band.first_row {
        let above = (band.first_row - 1) as u16;
        let mut run = (0usize, 0usize);
        let mark = |occlusion: &mut Occlusion, (lo, hi): (usize, usize)| {
            let hi = hi.min(tracked);
            for x in lo..hi {
                occlusion.next[x] = occlusion.next[x].min(above);
            }
            occlusion.touch(lo, hi);
        };
        for y in first..(band.first_row as i64).min(last + 1) {
            let (s0, s1) = crossings.span(y as f32, width);
            if s1 <= s0 {
                continue;
            }
            let (s0, s1) = (s0 as usize, s1 as usize);
            if run.1 > run.0 && s0 <= run.1 && s1 >= run.0 {
                run = (run.0.min(s0), run.1.max(s1));
            } else {
                mark(occlusion, run);
                run = (s0, s1);
            }
        }
        mark(occlusion, run);
        first = band.first_row as i64;
    }
    for y in first..=last {
        let yu = y as u16;
        // Nearer faces cover everything from here down: the rest of the triangle is hidden.
        if tiles.is_some_and(|tiles| occlusion.covers(tiles, yu)) {
            break;
        }
        let top = y as f32;
        let (s0, s1) = crossings.span(top, width);
        let row = (y as usize - band.first_row) * band.width;
        if s1 > s0 {
            for x in s0 as usize..s1 as usize {
                if x >= tracked {
                    under(band, row + x, 1.0, depth, colour);
                } else if yu < occlusion.covered[x] {
                    under(band, row + x, 1.0, depth, colour);
                    occlusion.next[x] = occlusion.next[x].min(yu);
                }
            }
            occlusion.touch(s0 as usize, s1 as usize);
        }
        // Partial pixels: columns the triangle reaches within this row but not at its top.
        if !edges || top >= partial_until {
            continue;
        }
        let (b0, b1) = crossings.span((top + 1.0).min(ymax - 1e-4), width);
        let (gap0, gap1) = if s1 > s0 { (s0, s1) } else { (b1, b1) };
        for x in (b0..gap0.min(b1)).chain(gap1.max(b0)..b1) {
            let xu = x as usize;
            if xu < tracked && yu >= occlusion.covered[xu] {
                continue;
            }
            let share = top + 1.0 - crossings.top(x as f32 + 0.5);
            if share > 0.0 {
                under(band, row + xu, share.min(1.0), depth, colour);
            }
        }
    }
}

/// Lays a face's share `alpha` of a pixel behind what nearer faces already left there, in
/// integers. The first face to bring a pixel past half coverage gives it its depth.
fn under(band: &mut FillBand, i: usize, alpha: f32, depth: u16, colour: u32) {
    let old = band.colour[i];
    let old_a = old >> 24;
    if old_a == 0 {
        let a = (alpha * 255.0 + 0.5) as u32;
        band.colour[i] = (colour & 0x00ff_ffff) | (a.min(255) << 24);
        if a >= 128 {
            band.depth[i] = depth;
        }
        return;
    }
    if old_a >= 255 {
        return;
    }
    // What still shows through the nearer faces takes this face's colour.
    let shows = ((255 - old_a) as f32 * alpha + 0.5) as u32;
    let out_a = (old_a + shows).min(255);
    let channel = |shift: u32| {
        let (near, far) = ((old >> shift) & 0xff, (colour >> shift) & 0xff);
        ((near * old_a + far * shows + out_a / 2) / out_a.max(1)).min(255) << shift
    };
    band.colour[i] = channel(16) | channel(8) | channel(0) | (out_a << 24);
    if old_a < 128 && out_a >= 128 {
        band.depth[i] = depth;
    }
}

/// How much terrain covers a pixel of the terrain buffer, 0 to 1.
pub fn coverage(packed: u32) -> f32 {
    (packed >> 24) as f32 * (1.0 / 255.0)
}

/// How much a wireframe line shows for being up a cliff face: a land line near vertical on
/// screen and long is mostly dimmed, a few kept, by a hash of its place (`key`); any other
/// line shows whole.
fn face_line_fade(land: f32, dx: f32, dy: f32, key: u32) -> f32 {
    if land > 0.5 && dy.abs() > 2.5 * dx.abs() && dy.abs() > 24.0 {
        let h = (key.wrapping_mul(0x9e37_79b1) >> 24) as f32 / 255.0;
        0.18 + 0.82 * h * h * h
    } else {
        1.0
    }
}

/// Draws every level's wireframe into a band of canvas rows, faded in by `gain`. A line point
/// shows where no nearer face covers it: `depth` is the band's half-resolution depth codes,
/// `half_width` wide from half-resolution row `half_first`. `frame_rows` holds every unturned
/// frame row whose points `place` can bring within two rows of the band: grid rows whose
/// lines lie wholly outside it are passed over without looking at their vertices.
pub fn draw_lines(
    levels: &[&LevelData],
    band: &mut Band,
    visible: &impl Fn(usize, usize, f32) -> bool,
    place: &impl Fn(f32, f32) -> (f32, f32),
    frame_rows: (f32, f32),
    gain: f32,
) {
    let misses = |range: (f32, f32)| range.1 < frame_rows.0 || range.0 > frame_rows.1;
    let top = band.first_row as f32 - 2.0;
    let bottom = (band.first_row + band.rows) as f32 + 2.0;
    let width = band.width as f32;
    let mood = levels.first().map_or(&NIGHT, |data| data.mood);
    let segment = |band: &mut Band, a: &Vertex, b: &Vertex, fade: f32, key: u32| {
        if !a.visible || !b.visible || fade <= 0.0 {
            return;
        }
        // Where the ends land on the canvas: through the frame's roll, if any.
        let moved = |v: &Vertex| {
            let (sx, sy) = place(v.sx, v.sy);
            Vertex { sx, sy, ..*v }
        };
        let (a, b) = (&moved(a), &moved(b));
        if (a.sy < top && b.sy < top) || (a.sy > bottom && b.sy > bottom) {
            return;
        }
        if (a.sx < 0.0 && b.sx < 0.0) || (a.sx >= width && b.sx >= width) {
            return;
        }
        let (ba, bb) = (a.bright * fade, b.bright * fade);
        if ba.max(bb) < 0.02 {
            return;
        }
        // Up a cliff face, long lines near vertical on screen read as a fence: most are dimmed,
        // a few kept, by a hash of the line's place, so the face reads as broken rock.
        let (dx, dy) = (b.sx - a.sx, b.sy - a.sy);
        let rock = face_line_fade(a.land.min(b.land), dx, dy, key);
        let (ba, bb) = (ba * rock, bb * rock);
        // No skipping a segment hidden at its ends and middle: which band judged it decided
        // whether its pixels in between were drawn, so frames changed with the band cuts.
        let end = |v: &Vertex, bright: f32| End {
            x: v.sx,
            y: v.sy,
            depth: v.depth,
            colour: {
                let colour = line_colour(bright, v.land, v.lift, v.tint, mood);
                // In the moon's glade, toward its silver, as far as the line shows.
                let share = v.glade * fade * rock;
                if share > 0.0 {
                    std::array::from_fn(|i| colour[i] + (GLADE_COLOUR[i] - colour[i]) * share)
                } else {
                    colour
                }
            }
            .map(|c| c * gain),
        };
        line(band, end(a, ba), end(b, bb), visible);
    };
    for data in levels {
        // Lines between the coarser level's rows fade out as their vertices morph.
        let between = |a: &Vertex, b: &Vertex| 1.0 - (a.morph + b.morph) / 2.0;
        for r in 0..data.side {
            // A row's lines run along it and down to the next row: both rows' visible
            // vertices bound them, and lines through hidden vertices are never drawn.
            let below = data.row_y.get(r + 1).copied().unwrap_or(EMPTY_Y);
            let here = data.row_y[r];
            if misses((here.0.min(below.0), here.1.max(below.1))) {
                continue;
            }
            let (lo, hi) = data.spans[r];
            let odd_row = (data.origin.1 + r as i64) & 1 == 1;
            for c in lo as usize..hi as usize {
                let a = data.vertex(r, c);
                let a_hole = data.in_hole(r, c);
                if c + 1 < hi as usize && !(a_hole && data.in_hole(r, c + 1)) {
                    let b = data.vertex(r, c + 1);
                    let fade = if odd_row { between(a, b) } else { 1.0 };
                    let key = (data.origin.0 + c as i64) as u32
                        ^ ((data.origin.1 + r as i64) as u32).rotate_left(16);
                    segment(band, a, b, fade * a.thin_row.min(b.thin_row), key);
                }
                if r + 1 < data.side && data.has(r + 1, c) && !(a_hole && data.in_hole(r + 1, c)) {
                    let b = data.vertex(r + 1, c);
                    let fade = if (data.origin.0 + c as i64) & 1 == 1 {
                        between(a, b)
                    } else {
                        1.0
                    };
                    let key = (data.origin.0 + c as i64) as u32
                        ^ ((data.origin.1 + r as i64) as u32).rotate_left(16)
                        ^ 0x5bd1_e995;
                    segment(band, a, b, fade * a.thin_col.min(b.thin_col), key);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(time: f64) -> TerrainFrame {
        let (camera_x, camera_z) = TODAY.ship_position(time);
        TerrainFrame {
            camera_x,
            camera_z,
            camera_height: CAMERA_HEIGHT,
            time,
            sin_yaw: 0.0,
            cos_yaw: 1.0,
            focal: 1371.0,
            cx: 960.0,
            cy: 756.0,
            sin_pitch: 0.0,
            cos_pitch: 1.0,
            wedge_tan: 960.0 / 1371.0,
            impacts: [None; MAX_IMPACTS],
            mood: &NIGHT,
            sun: NIGHT.sun,
            sun_glint: 0.0,
            glade: None,
            rings: [None; MAX_RINGS],
            kings: [None; MAX_KINGS],
        }
    }

    fn prepared(seed: u64, f: &TerrainFrame) -> Terrain {
        let terrain = Terrain::new(seed);
        terrain.warm(f.time);
        for l in 0..LEVELS {
            terrain.prepare(l, f);
        }
        terrain
    }

    /// The highest the ground stands, as an elevation (radians) from the bridge at the cove's
    /// centre, along world bearing `degrees`, out to 30 km.
    fn skyline(terrain: &Terrain, degrees: f32) -> f32 {
        let (s, c) = degrees.to_radians().sin_cos();
        let mut best = -1.0f32;
        let mut d = 20.0f32;
        while d < 30_000.0 {
            let [h, _] = terrain.ground_at(f64::from(s * d), f64::from(c * d) - 50.0);
            best = best.max((h - CAMERA_HEIGHT).atan2(d));
            d *= 1.01;
        }
        best
    }

    #[test]
    fn a_cove_facing_the_low_sun_has_a_low_plain_behind_its_beaches() {
        let sun = super::super::mood::GLOAMING.sun;
        let gloaming_sun = (sun.elevation - sun.radius).to_degrees();
        let mut higher = 0;
        for seed in 1..=6 {
            let (plain, hills) = (Terrain::with_plain(seed, true), Terrain::new(seed));
            // Across the plain the land lies under the gloaming sun's lower limb.
            for bearing in [76.0, 90.0, 104.0, 110.0] {
                let top = skyline(&plain, bearing).to_degrees();
                assert!(top < gloaming_sun, "seed {seed} at {bearing}: {top}");
                higher += usize::from(skyline(&hills, bearing).to_degrees() > gloaming_sun);
            }
            // Land there still, with its sand and cover, not open sea.
            let (s, c) = 90f64.to_radians().sin_cos();
            assert!(plain.ground_at(s * 2500.0, c * 2500.0)[1] > 0.99);
            // Elsewhere the land is the same to the bit.
            for (bearing, d) in [
                (0.0f64, 3000.0),
                (30.0, 6000.0),
                (300.0, 2000.0),
                (140.0, 900.0),
            ] {
                let (s, c) = bearing.to_radians().sin_cos();
                let (x, z) = (s * d, c * d);
                assert_eq!(plain.ground_at(x, z), hills.ground_at(x, z), "{bearing}");
            }
        }
        // Without the plain, the hills behind the beaches mostly hide that low a sun.
        assert!(higher >= 12, "{higher}");
    }

    #[test]
    fn ring_waves_lift_the_fine_sea_levels_and_only_those() {
        let time = 300.0;
        let mut f = frame(time);
        let plain = prepared(1, &f);
        f.rings[0] = Some(Ring {
            x: f.camera_x + 150.0,
            z: f.camera_z - 100.0,
            time: time - 15.0,
            amplitude: super::super::meteors::RING_PEAK,
        });
        let ringed = prepared(1, &f);
        let moved: Vec<f32> = (0..LEVELS)
            .map(|l| {
                let (a, b) = (
                    plain.levels[l].read().expect("lock"),
                    ringed.levels[l].read().expect("lock"),
                );
                a.heights
                    .iter()
                    .zip(&b.heights)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0, f32::max)
            })
            .collect();
        assert!(
            moved[0] > 0.5 && moved[1] > 0.3 && moved[2] > 0.3,
            "{moved:?}"
        );
        assert!(moved[3..].iter().all(|&m| m == 0.0), "{moved:?}");
        assert!(
            moved.iter().all(|&m| m <= super::super::meteors::RING_PEAK),
            "{moved:?}"
        );
    }

    #[test]
    fn each_level_is_centred_on_the_ship_and_its_hole_is_the_finer_level() {
        for time in [0.0, 12.3, 987.6, 3.6e4] {
            let f = frame(time);
            let terrain = prepared(1, &f);
            for l in 0..LEVELS {
                let data = terrain.levels[l].read().unwrap();
                let (ci, ck) = data.camera;
                let half = data.half as f64;
                assert!(
                    (ci - half).abs() <= 1.0 && (ck - half).abs() <= 1.0,
                    "level {l}"
                );
                if l == 0 {
                    assert!(data.hole.is_none());
                    continue;
                }
                let finer = terrain.levels[l - 1].read().unwrap();
                let (fi, fk) = finer.origin;
                assert_eq!(fi % 2, 0);
                assert_eq!(fk % 2, 0);
                assert_eq!(
                    data.hole,
                    Some([fi / 2, fi / 2 + finer.half, fk / 2, fk / 2 + finer.half]),
                    "level {l} at {time}"
                );
            }
        }
    }

    #[test]
    fn the_store_keeps_what_it_made_and_makes_what_comes_into_range() {
        let terrain = Terrain::new(2);
        terrain.warm(0.0);
        // Sail on for a minute: the level-0 centre moves many cells.
        let f = frame(60.0);
        terrain.prepare(0, &f);
        let fresh = Terrain::new(2);
        fresh.warm(60.0);
        let (a, b) = (
            terrain.levels[0].read().unwrap(),
            fresh.levels[0].read().unwrap(),
        );
        assert_ne!(a.stored, Some((-HALVES[0] - 1, -HALVES[0] - 1)));
        assert_eq!(a.stored, b.stored);
        assert!(a.store == b.store, "the stores differ");
    }

    #[test]
    fn the_cove_has_cliffs_north_beaches_east_open_sea_south_and_mountains_behind() {
        let terrain = Terrain::new(3);
        // From the ship at `time`, the ground `distance` metres out on world bearing `degrees`.
        let at = |time: f64, degrees: f64, distance: f64| {
            let (x, z) = TODAY.ship_position(time);
            let (s, c) = degrees.to_radians().sin_cos();
            terrain.ground(x + distance * s, z + distance * c)
        };
        let shore_along = |time: f64, degrees: f64| {
            (0..1000)
                .map(|n| n as f64 * 10.0)
                .find(|&d| at(time, degrees, d)[1] >= 0.5)
        };
        let mut nearest = f64::MAX;
        let (mut peak, mut prairie_max): (f32, f32) = (0.0, 0.0);
        let (mut tops, mut beach_high): (Vec<f32>, f32) = (Vec::new(), 0.0);
        for step in 0..40 {
            let time = step as f64 * 97.0;
            // Out to sea, south and west, nothing for 15 km.
            for degrees in [160.0, 200.0, 240.0, 280.0] {
                assert!(
                    (0..150).all(|n| at(time, degrees, n as f64 * 100.0)[1] == 0.0),
                    "land at {degrees} degrees"
                );
            }
            // Round the land arc, the shore is never under 600 m off.
            for d in 0..=38 {
                let degrees = 300.0 + 5.0 * d as f64;
                let shore = shore_along(time, degrees).expect("no shore on the land arc");
                nearest = nearest.min(shore);
            }
            // North: a sea cliff, then mountains; east: a beach.
            let north = shore_along(time, 0.0).unwrap();
            // Cliff tops 50 m in, across the north.
            for d in 0..=16 {
                let degrees = 340.0 + 2.5 * d as f64;
                if let Some(shore) = shore_along(time, degrees) {
                    tops.push(at(time, degrees, shore + 50.0)[0]);
                }
            }
            let east = shore_along(time, 95.0).unwrap();
            beach_high = beach_high.max(at(time, 95.0, east + 50.0)[0]);
            for n in 0..80 {
                let inland = n as f64 * 100.0;
                for degrees in [340.0, 0.0, 20.0] {
                    let h = at(time, degrees, north + inland)[0];
                    if (1500.0..4500.0).contains(&inland) {
                        peak = peak.max(h);
                    }
                    if inland >= 5600.0 {
                        prairie_max = prairie_max.max(h);
                    }
                }
            }
        }
        assert!(nearest >= 600.0, "the shore came within {nearest} m");
        // Tall bluffs, lower stretches and gaps: varied, but cliffs for the most part.
        tops.sort_by(f32::total_cmp);
        let (low, median, tall) = (tops[0], tops[tops.len() / 2], tops[tops.len() - 1]);
        eprintln!("CLIFFS north tops {low:.0}..{tall:.0} m, median {median:.0}");
        assert!(tall > 120.0, "tallest north cliff {tall} m");
        assert!(median > 50.0, "median north cliff {median} m");
        assert!(tall - low > 60.0, "north cliffs all alike: {low}..{tall} m");
        assert!(beach_high < 8.0, "east beach {beach_high} m high 50 m in");
        assert!((600.0..=1200.0).contains(&peak), "tallest peak {peak} m");
        assert!(
            prairie_max > 10.0 && prairie_max < 120.0,
            "prairie {prairie_max} m"
        );
    }

    #[test]
    fn lines_up_cliff_faces_are_broken_up_and_others_kept() {
        let fades: Vec<f32> = (0..2000u32)
            .map(|k| face_line_fade(1.0, 3.0, 60.0, k.wrapping_mul(7919)))
            .collect();
        let mean = fades.iter().sum::<f32>() / fades.len() as f32;
        let kept = fades.iter().filter(|&&f| f > 0.8).count();
        eprintln!("ROCK face lines mean {mean:.2}, {kept} of 2000 kept bright");
        assert!(mean < 0.45, "{mean}");
        assert!((20..400).contains(&kept), "{kept}");
        // Sea lines, flat lines and short ones show whole.
        assert_eq!(face_line_fade(0.0, 3.0, 60.0, 5), 1.0);
        assert_eq!(face_line_fade(1.0, 60.0, 30.0, 5), 1.0);
        assert_eq!(face_line_fade(1.0, 2.0, 10.0, 5), 1.0);
    }

    #[test]
    fn each_cover_shows_where_it_belongs() {
        let biomes = Biomes {
            treeline: 400.0,
            snowline: 900.0,
        };
        let top = |w: [f32; 6]| (0..6).max_by(|&a, &b| w[a].total_cmp(&w[b])).unwrap();
        let cases = [
            ("beach", 2.0, 0.05, 0.0, 30.0, SAND),
            ("low wood", 150.0, 0.4, 0.0, 1000.0, FOREST),
            ("alpine meadow", 650.0, 0.3, 0.0, 3000.0, GRASS),
            ("sea cliff", 60.0, 2.0, 0.0, 20.0, CLIFF_ROCK),
            ("high crag", 700.0, 1.6, 0.0, 3000.0, SCREE),
            ("summit", 1100.0, 0.2, 0.0, 4000.0, SNOW),
        ];
        for (name, height, slope, south, inland, cover) in cases {
            let w = biome_weights(height, slope, south, inland, 0.0, &biomes);
            assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-4, "{name}: {w:?}");
            assert_eq!(top(w), cover, "{name}: {w:?}");
        }
        // Snow lies lower on faces turned from the sun (south, at this latitude).
        let snow = |south: f32| biome_weights(800.0, 0.3, south, 3000.0, 0.0, &biomes)[SNOW];
        assert!(
            snow(1.0) > 0.5 && snow(-1.0) < 0.1,
            "{} {}",
            snow(1.0),
            snow(-1.0)
        );
    }

    #[test]
    fn each_run_has_its_own_mountains_snow_and_trees() {
        let runs: Vec<Relief> = (0..300u64).map(Relief::new).collect();
        let peaks: Vec<f32> = runs.iter().map(|r| r.peak).collect();
        let (low, high) = peaks
            .iter()
            .fold((f32::MAX, 0.0f32), |(lo, hi), &p| (lo.min(p), hi.max(p)));
        let plateaus = runs.iter().filter(|r| r.plateau > 0.0).count();
        eprintln!("RELIEF peaks {low:.0}..{high:.0} m, {plateaus} of 300 with plateaus");
        assert!(low >= 500.0 && high <= 1500.0 && low < 650.0 && high > 1350.0);
        assert!((60..150).contains(&plateaus), "{plateaus}");
        for r in &runs {
            assert!(r.biomes.snowline >= r.biomes.treeline + 200.0, "{r:?}");
            assert!((1.0..=1.8).contains(&r.sharp) && (0.4..=0.6).contains(&r.rough));
        }
        assert_eq!(Relief::new(7), Relief::new(7));
        // A taller run's mountains stand taller.
        let terrain = |seed: u64| Terrain::new(seed);
        let (tall, short) = {
            let mut by_peak: Vec<u64> = (0..300u64).collect();
            by_peak.sort_by(|&a, &b| peaks[a as usize].total_cmp(&peaks[b as usize]));
            (by_peak[299], by_peak[0])
        };
        let highest = |t: &Terrain| {
            (0..400)
                .flat_map(|i| (0..20).map(move |j| (i, j)))
                .map(|(i, j)| {
                    let (s, c) = (f64::from(i) * 0.0045 - 0.9).sin_cos();
                    let d = 2500.0 + f64::from(j) * 150.0;
                    t.ground(s * d, c * d)[0]
                })
                .fold(0.0f32, f32::max)
        };
        let (h_tall, h_short) = (highest(&terrain(tall)), highest(&terrain(short)));
        eprintln!("RELIEF highest ground: tall run {h_tall:.0} m, short run {h_short:.0} m");
        assert!(h_tall > h_short * 1.5, "{h_tall} {h_short}");
    }

    /// `cargo test --release --lib relief_probe -- --ignored --nocapture`: each seed s land.
    #[test]
    #[ignore]
    fn relief_probe() {
        for seed in 1..=40u64 {
            let r = Relief::new(seed);
            eprintln!(
                "RELIEF seed {seed}: peak {:.0} snow {:.0} trees {:.0} plateau {:.2}",
                r.peak, r.biomes.snowline, r.biomes.treeline, r.plateau
            );
        }
    }

    #[test]
    fn snow_stays_under_each_moods_cap_and_fits_the_face_buffer() {
        let snow = biome_tint(&std::array::from_fn(|i| if i == SNOW { 1.0 } else { 0.0 }));
        for mood in [
            &NIGHT,
            &crate::skyfall::mood::DAWN,
            &crate::skyfall::mood::GLOAMING,
        ] {
            let lit = face_colour(1.0, 1.0, 0.0, snow, mood);
            let y = crate::skyfall::palette::luma(lit);
            let fits = lit.iter().all(|&c| c * mood.face_scale() <= 255.0);
            eprintln!(
                "SNOW {}: luma {:.3} (cap {}), fits {fits}",
                mood.name, y, mood.luma_cap
            );
            assert!(y < mood.luma_cap, "{}: {y}", mood.name);
            assert!(fits, "{}: {lit:?}", mood.name);
            // And it does lighten the land it lies on.
            let plain = crate::skyfall::palette::luma(face_colour(1.0, 1.0, 0.0, NO_TINT, mood));
            assert!(y > plain * 1.2, "{}: snow {y} on land {plain}", mood.name);
        }
    }

    #[test]
    fn a_level_morphs_onto_the_coarser_grid_at_its_outer_edge() {
        let f = frame(77.7);
        let terrain = prepared(3, &f);
        let data = terrain.levels[1].read().unwrap();
        // Looking along world z is looking towards +k and -i: the far edge is the last row.
        let r = data.side - 1;
        let (lo, hi) = data.spans[r];
        let mut checked = 0;
        for c in lo as usize + 1..hi as usize - 1 {
            if (data.origin.0 + c as i64) & 1 == 1 {
                let (a, b, d) = (
                    data.vertex(r, c - 1),
                    data.vertex(r, c),
                    data.vertex(r, c + 1),
                );
                assert!((b.morph - 1.0).abs() < 1e-6);
                // Back to world heights: perspective moves the screen midpoint.
                let y = |v: &Vertex| f.camera_height - (v.sy - f.cy) * v.depth / f.focal;
                let mid = (y(a) + y(d)) / 2.0;
                assert!((y(b) - mid).abs() < 0.05, "column {c}: {} vs {mid}", y(b));
                checked += 1;
            }
        }
        assert!(checked > 10, "only {checked} edge vertices in view");
        // Vertices near the ship don't morph.
        let near = data.vertex(data.half as usize + 8, data.half as usize - 8);
        assert_eq!(near.morph, 0.0);
    }

    #[test]
    fn a_shockwave_ring_spreads_lifts_and_fades() {
        let impact = Impact {
            x: 100.0,
            z: 50_000.0,
            time: 10.0,
        };
        // Two seconds on, the ring is two seconds of SHOCK_SPEED out.
        let ring = SHOCK_SPEED * 2.0;
        let at =
            |dist: f32, time: f64| shock_lift(&impact, time, 100.0 + f64::from(dist), 50_000.0);
        assert!(at(ring, 12.0) > 0.6);
        assert!(at(ring, 12.0) > at(ring - 3.0 * SHOCK_WIDTH, 12.0) * 5.0);
        assert_eq!(at(0.0, 9.0), 0.0, "before the impact");
        assert_eq!(
            at(ring, 10.0 + f64::from(SHOCK_LIFE)),
            0.0,
            "after its life"
        );
        assert!(
            at(ring * 2.0, 14.0) < at(ring, 12.0),
            "it fades as it spreads"
        );
        // Through the terrain: an impact 3 km ahead brightens the vertices its ring passes.
        let mut f = frame(40.0);
        f.impacts[0] = Some(Impact {
            x: f.camera_x,
            z: f.camera_z + 3000.0,
            time: f.time - 1.0,
        });
        let terrain = prepared(4, &f);
        let lifted: usize = (0..LEVELS)
            .map(|l| {
                let data = terrain.levels[l].read().unwrap();
                (0..SIDE)
                    .flat_map(|r| {
                        let (lo, hi) = data.spans[r];
                        (lo as usize..hi as usize).map(move |c| (r, c))
                    })
                    .filter(|&(r, c)| data.vertex(r, c).lift > 0.5)
                    .count()
            })
            .sum();
        assert!(lifted > 0, "no vertex on the ring was lifted");
    }

    #[test]
    fn the_land_draws_the_runs_own_sea() {
        let hash = |terrain: Terrain| {
            let f = frame(40.0);
            terrain.warm(f.time);
            for l in 0..LEVELS {
                terrain.prepare(l, &f);
            }
            (0..LEVELS)
                .map(|l| terrain.levels[l].read().unwrap().vertex_hash())
                .collect::<Vec<_>>()
        };
        let today = hash(Terrain::new(4));
        assert_eq!(today, hash(Terrain::new(4).with_sea(TODAY)));
        // Another run's waves move the sea's vertices, on today's round so the levels sit alike:
        // its wavevectors alone, and its weights alone.
        let other = Sea::for_run(3);
        let waves = Sea {
            waves: other.waves,
            ..TODAY
        };
        let weights = Sea {
            weights: other.weights,
            ..TODAY
        };
        assert_ne!(today, hash(Terrain::new(4).with_sea(waves)));
        assert_ne!(today, hash(Terrain::new(4).with_sea(weights)));
    }

    #[test]
    fn a_king_wave_lifts_and_shades_the_water_it_crosses() {
        let f = frame(40.0);
        let king = |height: f32| super::super::king::King {
            pass: (f.camera_x, f.camera_z + 300.0),
            pass_time: f.time,
            dir: (0.0, 1.0),
            height,
            crests: 1,
        };
        let shaded = |kings: [Option<super::super::king::King>; MAX_KINGS]| {
            let terrain = prepared(4, &TerrainFrame { kings, ..f });
            // Every level: the crest may lie in the finest level's square, a hole in the next.
            (0..LEVELS).fold((0usize, 0u64), |(ringed, hash), l| {
                let data = terrain.levels[l].read().unwrap();
                let here = (0..SIDE)
                    .flat_map(|r| {
                        let (lo, hi) = data.spans[r];
                        (lo as usize..hi as usize).map(move |c| (r, c))
                    })
                    .filter(|&(r, c)| data.vertex(r, c).ringed)
                    .count();
                (ringed + here, hash.wrapping_mul(31) ^ data.vertex_hash())
            })
        };
        let (none, plain) = shaded([None; MAX_KINGS]);
        let (with, lifted) = shaded([Some(king(4.0)), None, None]);
        eprintln!("KINGWATER ringed vertices {none} without, {with} with");
        assert_ne!(plain, lifted);
        assert!(with > none + 50, "{none} {with}");
    }

    #[test]
    fn a_vertex_fits_one_cache_line() {
        // Every level walks thousands a frame; at 68 bytes they straddled lines and each
        // terrain stage paid for it.
        assert!(
            std::mem::size_of::<Vertex>() <= 64,
            "{}",
            std::mem::size_of::<Vertex>()
        );
    }

    #[test]
    fn a_glade_out_of_reach_of_the_view_is_skipped_and_one_in_reach_kept() {
        let moon = |bearing: f32| Glade {
            light: [bearing.sin(), 0.0, bearing.cos()],
            strength: 1.0,
        };
        let f = |bearing: f32| TerrainFrame {
            glade: Some(moon(bearing)),
            ..frame(40.0)
        };
        // Yaw 0, wedge about 35 degrees: reach 35 + 63.4 + 28.6, about 127 degrees.
        assert!(frame_glade(&f(0.0)).is_some());
        assert!(frame_glade(&f(2.0)).is_some());
        assert!(frame_glade(&f(-2.0)).is_some());
        assert!(frame_glade(&f(2.4)).is_none());
        assert!(frame_glade(&f(std::f32::consts::PI)).is_none());
        let (_, (s, c)) = frame_glade(&f(0.7)).expect("kept");
        assert!((s - 0.7f32.sin()).abs() < 1e-6 && (c - 0.7f32.cos()).abs() < 1e-6);
    }

    /// Every visible vertex of every level after `prepared`, as (screen x, glade share).
    fn glade_shares(terrain: &Terrain) -> Vec<(f32, f32)> {
        (0..LEVELS)
            .flat_map(|l| {
                let data = terrain.levels[l].read().unwrap();
                (0..SIDE)
                    .flat_map(|r| {
                        let (lo, hi) = data.spans[r];
                        (lo as usize..hi as usize).map(move |c| (r, c))
                    })
                    .map(|(r, c)| *data.vertex(r, c))
                    .filter(|v| v.visible)
                    .map(|v| (v.sx, v.glade))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    #[test]
    fn the_glade_lies_on_the_sea_under_the_moon_and_nowhere_else() {
        let moon = |bearing: f32| {
            let (s, c) = bearing.sin_cos();
            let (se, ce) = 6.0f32.to_radians().sin_cos();
            Glade {
                light: [s * ce, se, c * ce],
                strength: 1.0,
            }
        };
        let base = frame(40.0);
        for bearing in [-0.25f32, 0.25] {
            let f = TerrainFrame {
                glade: Some(moon(bearing)),
                ..base
            };
            let shares = glade_shares(&prepared(4, &f));
            let total: f32 = shares.iter().map(|s| s.1).sum();
            let centre = shares.iter().map(|s| s.0 * s.1).sum::<f32>() / total;
            let under = f.cx + f.focal * bearing.tan();
            eprintln!(
                "GLADE bearing {bearing}: total {total:.1}, centre {centre:.0}, moon over {under:.0}"
            );
            assert!(total > 20.0, "bearing {bearing}: glade total {total}");
            assert!(
                (centre - under).abs() < 120.0,
                "bearing {bearing}: centre {centre} under {under}"
            );
            // Only sea lines carry it, and never past full.
            assert!(shares.iter().all(|s| (0.0..=1.0).contains(&s.1)));
        }
        // No moon, or a moon behind the eye: no glade anywhere.
        for glade in [None, Some(moon(std::f32::consts::PI))] {
            let f = TerrainFrame { glade, ..base };
            assert!(
                glade_shares(&prepared(4, &f)).iter().all(|s| s.1 == 0.0),
                "{glade:?}"
            );
        }
    }

    #[test]
    fn vertices_follow_the_float_horizon_exactly() {
        let terrain = Terrain::new(6);
        let f = frame(222.2);
        terrain.warm(f.time);
        let at = |cy: f32| {
            let frame = TerrainFrame { cy, ..f };
            terrain.prepare(3, &frame);
            let data = terrain.levels[3].read().unwrap();
            (0..SIDE)
                .flat_map(|r| {
                    let (lo, hi) = data.spans[r];
                    (lo as usize..hi as usize).map(move |c| (r, c))
                })
                .map(|(r, c)| *data.vertex(r, c))
                .collect::<Vec<_>>()
        };
        let (a, b) = (at(756.0), at(756.37));
        assert!(a.len() > 1000);
        for (u, v) in a.iter().zip(&b) {
            if u.visible {
                assert!((v.sy - u.sy - 0.37).abs() < 1e-3, "{} -> {}", u.sy, v.sy);
                assert_eq!(u.sx, v.sx);
            }
        }
    }

    #[test]
    fn a_walk_stopped_at_the_last_reaching_line_misses_no_cell_that_reaches() {
        let terrain = Terrain::new(6);
        let f = frame(222.2);
        terrain.warm(f.time);
        let (mut stopped_short, mut checked, mut columns) = (0, 0, 0);
        // The grid lies at 45 degrees: looking north, the walk runs along rows; looking
        // south-east, along columns.
        let east = TerrainFrame {
            sin_yaw: FRAC_1_SQRT_2 as f32,
            cos_yaw: -FRAC_1_SQRT_2 as f32,
            ..f
        };
        for (l, f) in (0..terrain.levels.len()).flat_map(|l| [(l, f), (l, east)]) {
            terrain.prepare(l, &f);
            let data = terrain.levels[l].read().unwrap();
            columns += usize::from(!data.rows_major);
            let reaches = |rows: (f32, f32), r: usize, c: usize| {
                let ys = [(r, c), (r, c + 1), (r + 1, c + 1), (r + 1, c)]
                    .map(|(r, c)| data.vertex(r, c).sy);
                let (lo, hi) = ys
                    .iter()
                    .fold((f32::MAX, f32::MIN), |(a, b), &y| (a.min(y), b.max(y)));
                hi >= rows.0 && lo < rows.1
            };
            for rows in [
                (0.0, 400.0),
                (300.0, 500.0),
                (560.0, 760.0),
                (800.0, 1080.0),
            ] {
                let (mut all, mut all_reaching) = (0usize, Vec::new());
                data.front_to_back((0.0, 1080.0), None, |r, c| {
                    all += 1;
                    if reaches(rows, r, c) {
                        all_reaching.push((r, c));
                    }
                });
                let until = data.last_reaching(rows);
                let (mut some, mut some_reaching) = (0usize, Vec::new());
                if until.is_some() {
                    data.front_to_back((0.0, 1080.0), until, |r, c| {
                        some += 1;
                        if reaches(rows, r, c) {
                            some_reaching.push((r, c));
                        }
                    });
                }
                assert_eq!(all_reaching, some_reaching, "level {l} rows {rows:?}");
                checked += all_reaching.len();
                if some < all {
                    stopped_short += 1;
                }
            }
        }
        // Positive controls: cells were compared, and some walks did stop early.
        assert!(checked > 1000, "{checked}");
        assert!(stopped_short > 0);
        assert!(columns > 0, "no walk ran along columns");
    }

    /// Fills the faces far to near, each overwriting the pixel centres it covers: the painter's
    /// reference for the front-to-back fill.
    fn painted(levels: &[&LevelData], width: usize, height: usize) -> Vec<u16> {
        let mut faces = Vec::new();
        for data in levels {
            data.front_to_back((f32::MIN, f32::MAX), None, |r, c| {
                let q = [
                    *data.vertex(r, c),
                    *data.vertex(r, c + 1),
                    *data.vertex(r + 1, c + 1),
                    *data.vertex(r + 1, c),
                ];
                // As fill: open sea is left to compose.
                if q.iter().all(|v| v.visible) && q.iter().any(|v| v.land > 0.0 || v.ringed) {
                    let depth = q.iter().map(|v| v.depth).sum::<f32>() / 4.0;
                    faces.push((depth, q.map(|v| (v.sx * 0.5, v.sy * 0.5))));
                }
            });
        }
        faces.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut out = vec![SKY; width * height];
        for (depth, p) in faces {
            let code = depth_code(depth);
            for tri in [[p[0], p[1], p[2]], [p[0], p[2], p[3]]] {
                let ymin = tri.iter().map(|v| v.1).fold(f32::MAX, f32::min).max(0.0);
                let ymax = tri.iter().map(|v| v.1).fold(f32::MIN, f32::max);
                for y in ymin as usize..(ymax.max(0.0) as usize + 1).min(height) {
                    // Where `face` samples a solid pixel: its column's centre, at the row's top.
                    let (s0, s1) = span_at(&tri, y as f32, width as i64);
                    for x in s0..s1 {
                        out[y * width + x as usize] = code;
                    }
                }
            }
        }
        out
    }

    #[test]
    fn the_front_to_back_fill_matches_a_painter_far_to_near() {
        // The coast is to port. The last view turns to it: rays there cross several cells of
        // a line, over land, so the order within a line counts.
        for (time, yaw) in [(30.0, 0.0f32), (400.0, -0.3), (900.0, 0.35), (600.0, -1.2)] {
            let f = TerrainFrame {
                sin_yaw: yaw.sin(),
                cos_yaw: yaw.cos(),
                ..frame(time)
            };
            let terrain = prepared(7, &f);
            let guards: Vec<_> = terrain.levels.iter().map(|l| l.read().unwrap()).collect();
            let levels: Vec<&LevelData> = guards.iter().map(|g| &**g).collect();
            let (width, height) = (960, 540);
            let mut depth = vec![SKY; width * height];
            let mut colour = vec![0u32; width * height];
            fill(
                &levels,
                &mut FillBand {
                    depth: &mut depth,
                    colour: &mut colour,
                    width,
                    first_row: 0,
                    rows: height,
                },
            );
            let reference = painted(&levels, width, height);
            // Every pixel the painter covers must be covered by the fill at a depth within 3% (or
            // 16 m), within a pixel: the two rasterisers place shared edges a pixel apart and
            // blend sub-pixel top edges differently. A face drawn in the wrong order, or a hole,
            // disagrees over its whole area.
            let (mut solid, mut same) = (0usize, 0usize);
            for y in 1..height - 1 {
                for x in 1..width - 1 {
                    let want = reference[y * width + x];
                    if want == SKY {
                        continue;
                    }
                    solid += 1;
                    let close = |d: u16| {
                        let (a, b) = (f32::from(want), f32::from(d));
                        d != SKY && (a - b).abs() <= (0.03 * a).max(8.0)
                    };
                    let near = (y - 1..=y + 1)
                        .any(|yy| (x - 1..=x + 1).any(|xx| close(depth[yy * width + xx])));
                    same += usize::from(near);
                }
            }
            let share = same as f64 / solid as f64;
            assert!(solid > 20_000, "only {solid} solid pixels");
            assert!(share > 0.99, "yaw {yaw}: {share:.4} of solid pixels agree");
        }
    }

    /// `cargo test --release --lib fill_bench -- --ignored --nocapture`: single-band fill and
    /// line times at full half resolution, for tuning.
    #[test]
    #[ignore]
    fn fill_bench() {
        let (width, height) = (960usize, 540usize);
        let mut depth = vec![SKY; width * height];
        let mut colour = vec![0u32; width * height];
        let mut canvas = vec![0u8; width * 2 * height * 2 * 4];
        let (mut fills, mut lines) = (0.0f64, 0.0f64);
        let frames = [100.0, 400.0, 700.0, 1000.0];
        for time in frames {
            let f = frame(time);
            let terrain = prepared(1, &f);
            let guards: Vec<_> = terrain.levels.iter().map(|l| l.read().unwrap()).collect();
            let levels: Vec<&LevelData> = guards.iter().map(|g| &**g).collect();
            for rep in 0..12 {
                let started = std::time::Instant::now();
                fill(
                    &levels,
                    &mut FillBand {
                        depth: &mut depth,
                        colour: &mut colour,
                        width,
                        first_row: 0,
                        rows: height,
                    },
                );
                let filled = started.elapsed().as_secs_f64();
                let started = std::time::Instant::now();
                draw_lines(
                    &levels,
                    &mut Band {
                        pixels: &mut canvas,
                        width: width * 2,
                        first_row: 0,
                        rows: height * 2,
                    },
                    &|x: usize, y: usize, d: f32| line_shows(depth[(y / 2) * width + x / 2], d),
                    &|x, y| (x, y),
                    (f32::MIN, f32::MAX),
                    1.0,
                );
                if rep >= 2 {
                    fills += filled;
                    lines += started.elapsed().as_secs_f64();
                }
            }
        }
        let n = (frames.len() * 10) as f64;
        eprintln!(
            "BENCH fill {:.3} ms, lines {:.3} ms",
            fills / n * 1e3,
            lines / n * 1e3
        );
    }

    /// `cargo test --release --lib line_bench_by_level -- --ignored --nocapture`: per level and
    /// view yaw, the single-band fill and line times and how many line pixels are tested.
    #[test]
    #[ignore]
    fn line_bench_by_level() {
        let (width, height) = (960usize, 540usize);
        let mut depth = vec![SKY; width * height];
        let mut colour = vec![0u32; width * height];
        let mut canvas = vec![0u8; width * 2 * height * 2 * 4];
        for yaw_deg in [0.0f32, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0] {
            let (sin_yaw, cos_yaw) = yaw_deg.to_radians().sin_cos();
            let f = TerrainFrame {
                sin_yaw,
                cos_yaw,
                ..frame(400.0)
            };
            let terrain = prepared(1, &f);
            let guards: Vec<_> = terrain.levels.iter().map(|l| l.read().unwrap()).collect();
            let levels: Vec<&LevelData> = guards.iter().map(|g| &**g).collect();
            let started = std::time::Instant::now();
            for _ in 0..10 {
                fill(
                    &levels,
                    &mut FillBand {
                        depth: &mut depth,
                        colour: &mut colour,
                        width,
                        first_row: 0,
                        rows: height,
                    },
                );
            }
            let fill_ms = started.elapsed().as_secs_f64() * 100.0;
            let mut report = format!("yaw {yaw_deg:5.0}: fill {fill_ms:.3} ms; lines");
            for l in 0..LEVELS {
                let tested = std::cell::Cell::new(0usize);
                let started = std::time::Instant::now();
                for _ in 0..10 {
                    draw_lines(
                        &levels[l..=l],
                        &mut Band {
                            pixels: &mut canvas,
                            width: width * 2,
                            first_row: 0,
                            rows: height * 2,
                        },
                        &|x: usize, y: usize, d: f32| {
                            tested.set(tested.get() + 1);
                            line_shows(depth[(y / 2) * width + x / 2], d)
                        },
                        &|x, y| (x, y),
                        (f32::MIN, f32::MAX),
                        1.0,
                    );
                }
                let ms = started.elapsed().as_secs_f64() * 100.0;
                report += &format!(" L{l} {ms:.3}ms/{}k", tested.get() / 10_000);
            }
            eprintln!("BENCH {report}");
        }
    }

    /// `cargo test --release --lib parallax_rates -- --ignored --nocapture`: how fast
    /// world-fixed land straight ahead of the resting view slides across it, in degrees a
    /// second, from the ship's own path; the camera's turning comes on top.
    #[test]
    #[ignore]
    fn parallax_rates() {
        let terrain = Terrain::new(1);
        for (name, inland) in [
            ("shore", 0.0),
            ("foothills", 800.0),
            ("mid-hills", 1500.0),
            ("peaks", 3000.0),
            ("far peaks", 4500.0),
            ("prairie", 6000.0),
        ] {
            let (mut sum, mut n, mut distance) = (0.0f64, 0, 0.0f64);
            for step in 0..20 {
                let time = 40.0 + step as f64 * 61.0;
                let (x, z) = TODAY.ship_position(time);
                // March along azimuth 0 until `inland` metres past the shore.
                let shore = (0..2000)
                    .map(|i| i as f64 * 10.0)
                    .find(|&d| terrain.ground(x, z + d)[1] >= 0.5)
                    .expect("no shore ahead");
                let target = (x, z + shore + inland / (40.0f64.to_radians().cos()));
                let azimuth = |t: f64| {
                    let (sx, sz) = TODAY.ship_position(t);
                    (target.0 - sx).atan2(target.1 - sz)
                };
                sum += (azimuth(time + 0.5) - azimuth(time - 0.5))
                    .abs()
                    .to_degrees();
                distance += (target.1 - z).hypot(target.0 - x);
                n += 1;
            }
            eprintln!(
                "RATE {name}: {:.3} deg/s at {:.1} km",
                sum / f64::from(n),
                distance / f64::from(n) / 1000.0
            );
        }
    }

    /// `cargo test --release --lib prepare_bench -- --ignored --nocapture`: single-thread
    /// vertex preparation per level, for tuning.
    #[test]
    #[ignore]
    fn prepare_bench() {
        let mut per_level = [0.0f64; LEVELS];
        let frames = [100.0, 400.0, 700.0, 1000.0];
        for time in frames {
            let terrain = Terrain::new(1);
            terrain.warm(time);
            for rep in 0..12 {
                let f = frame(time + rep as f64 / 60.0);
                for (l, total) in per_level.iter_mut().enumerate() {
                    let started = std::time::Instant::now();
                    terrain.prepare(l, &f);
                    if rep >= 2 {
                        *total += started.elapsed().as_secs_f64();
                    }
                }
            }
        }
        let n = (frames.len() * 10) as f64;
        let ms: Vec<String> = per_level
            .iter()
            .map(|t| format!("{:.3}", t / n * 1e3))
            .collect();
        eprintln!(
            "BENCH prepare {:.3} ms, per level {}",
            per_level.iter().sum::<f64>() / n * 1e3,
            ms.join(" ")
        );
    }

    #[test]
    fn the_sea_sheen_stays_dark_and_smooth_down_to_the_ship() {
        use crate::skyfall::palette::luma;
        // Half-resolution rows from just under the horizon to the bottom of a 1080p frame.
        let (horizon, focal) = (378.0f32, 685.5f32);
        for mood in crate::skyfall::mood::MOODS {
            let lumas: Vec<f32> = (0..160)
                .map(|y| {
                    luma(sea_colour(
                        horizon + 0.5 + y as f32,
                        horizon,
                        focal,
                        2.0,
                        mood,
                    ))
                })
                .collect();
            let brightest = lumas.iter().copied().fold(0.0f32, f32::max);
            assert!(
                brightest < mood.luma_cap * 0.6,
                "{} sheen luma {brightest}",
                mood.name
            );
            // Right under the horizon each row spans kilometres; below, no steps.
            for (y, pair) in lumas.windows(2).enumerate().skip(5) {
                assert!(
                    (pair[1] - pair[0]).abs() < (0.015 * pair[0]).max(0.004),
                    "{} row {y}: {pair:?}",
                    mood.name
                );
            }
        }
        // At night the dissolved grid is brighter than the sea right under the ship.
        let night: Vec<f32> = [8.0f32, 150.0]
            .map(|y| luma(sea_colour(horizon + 0.5 + y, horizon, focal, 2.0, &NIGHT)))
            .to_vec();
        assert!(night[0] > night[1], "{night:?}");
        assert!(night[0] < 0.12, "{night:?}");
    }

    #[test]
    fn faces_and_lines_stay_dark() {
        use crate::skyfall::palette::luma;
        // Faces stay well under each mood's sky, lines under its cap, and every face fits
        // its packing scale.
        for mood in crate::skyfall::mood::MOODS {
            let face_limit = mood.luma_cap * 0.75;
            let scale = mood.face_scale();
            for shade in [0.0, 0.5, 1.0] {
                for land in [0.0, 1.0] {
                    for haze in [0.0, mood.haze_strength] {
                        let face = face_colour(shade, land, haze, NO_TINT, mood);
                        assert!(luma(face) < face_limit, "{} face {face:?}", mood.name);
                        assert!(face.iter().all(|&c| c * scale <= 255.5), "{}", mood.name);
                    }
                }
            }
            // Lines are drawn over the capped scene, so they hold to the cap themselves.
            for land in [0.0, 1.0] {
                for lift in [0.0, 1.0] {
                    let line = luma(line_colour(1.0, land, lift, NO_TINT, mood));
                    assert!(
                        line <= mood.luma_cap,
                        "{} line {line} on land {land}",
                        mood.name
                    );
                }
            }
        }
        // Night keeps quarter-step precision or finer until the dither.
        assert!(NIGHT.face_scale() >= 4.0);
        assert_eq!(
            unpack(pack([3.125, 0.5, 31.0], 8.0), 8.0),
            [3.125, 0.5, 31.0]
        );
    }

    #[test]
    fn nearer_faces_hide_farther_ones_and_hidden_faces_are_skipped() {
        let (width, rows) = (32usize, 24usize);
        let mut depth = vec![SKY; width * rows];
        let mut colour = vec![0u32; width * rows];
        let mut band = FillBand {
            depth: &mut depth,
            colour: &mut colour,
            width,
            first_row: 0,
            rows,
        };
        let mut occlusion = Occlusion::new(width, rows);
        // A near face covering rows 10 down, then a far face from row 4 down: the far one only
        // shows in rows 4 to 9.
        face(
            &mut band,
            &mut occlusion,
            [(-1.0, 10.0), (40.0, 10.0), (-1.0, 60.0)],
            100,
            0x11,
            true,
            (0, rows),
        );
        face(
            &mut band,
            &mut occlusion,
            [(40.0, 10.0), (40.0, 60.0), (-1.0, 60.0)],
            100,
            0x11,
            true,
            (0, rows),
        );
        occlusion.commit();
        face(
            &mut band,
            &mut occlusion,
            [(-1.0, 4.0), (40.0, 4.0), (-1.0, 60.0)],
            900,
            0x22,
            true,
            (0, rows),
        );
        face(
            &mut band,
            &mut occlusion,
            [(40.0, 4.0), (40.0, 60.0), (-1.0, 60.0)],
            900,
            0x22,
            true,
            (0, rows),
        );
        occlusion.commit();
        for y in 0..rows {
            let c = colour[y * width + 16] & 0xff;
            let want = if y < 4 {
                0
            } else if y < 10 {
                0x22
            } else {
                0x11
            };
            assert_eq!(c, want, "row {y}");
        }
        assert_eq!(depth[12 * width + 16], 100);
        assert_eq!(depth[6 * width + 16], 900);
        // A face wholly below the covered rows is skipped outright.
        assert!(occlusion.hides(0.0, 31.0, 5.0));
        assert!(!occlusion.hides(0.0, 31.0, 3.0));
    }

    #[test]
    fn a_rising_edge_moves_smoothly_not_a_row_at_a_time() {
        // A wide triangle whose flat top edge rises a tenth of a pixel at a time: the covered
        // area must grow by about a tenth of a row per column each step, with no jumps.
        let (width, rows) = (40usize, 20usize);
        let mut previous = None;
        for step in 0..=30 {
            let top = 10.0 - step as f32 * 0.1;
            let mut depth = vec![SKY; width * rows];
            let mut colour = vec![0u32; width * rows];
            let mut band = FillBand {
                depth: &mut depth,
                colour: &mut colour,
                width,
                first_row: 0,
                rows,
            };
            band.colour.fill(0);
            triangle(
                &mut band,
                [(-100.0, top), (200.0, top), (50.0, 400.0)],
                1,
                0x0001_0101,
            );
            let column = 20;
            let area: f32 = (0..rows)
                .map(|y| coverage(colour[y * width + column]))
                .sum();
            if let Some(before) = previous {
                let grew: f32 = area - before;
                assert!(
                    (0.0..0.2).contains(&grew),
                    "step {step}: area {before} -> {area}"
                );
            }
            previous = Some(area);
        }
    }

    #[test]
    fn a_triangle_fills_the_pixel_centres_inside_it_and_only_its_band() {
        let (width, rows) = (16, 8);
        let mut depth = vec![SKY; width * rows];
        let mut colour = vec![0u32; width * rows];
        let mut band = FillBand {
            depth: &mut depth,
            colour: &mut colour,
            width,
            first_row: 4,
            rows,
        };
        triangle(&mut band, [(2.0, 4.0), (10.0, 4.0), (2.0, 12.0)], 7, 9);
        // Row 4 (band row 0): columns with centres 2.5 to 9.5 are inside the triangle. Column 9
        // leaves it through the hypotenuse, a bottom edge, which counts as full: a nearer face
        // always covers a bottom edge.
        assert_eq!(&depth[2..10], &[7; 8]);
        assert_eq!(depth[1], SKY);
        assert_eq!(depth[10], SKY);
        assert_eq!(coverage(colour[9]), 1.0);
        // The hypotenuse narrows the span down the rows.
        let row = |y: usize| {
            depth[(y - 4) * width..(y - 3) * width]
                .iter()
                .filter(|&&d| d == 7)
                .count()
        };
        assert!(row(5) < row(4) && row(10) < row(6));
        assert_eq!(colour[2], 9 | 0xff00_0000);
        assert_eq!(coverage(colour[2]), 1.0);
        // A sloping top edge covers the pixels it crosses in part: here the top runs from
        // y 4 at x 2 to y 6 at x 10, so in row 5 column 6 (centre 6.5) meets it at 5.125.
        let mut depth = vec![SKY; width * rows];
        let mut colour = vec![0u32; width * rows];
        let mut band = FillBand {
            depth: &mut depth,
            colour: &mut colour,
            width,
            first_row: 4,
            rows,
        };
        triangle(&mut band, [(2.0, 4.0), (10.0, 6.0), (6.0, 11.0)], 3, 9);
        let share = coverage(colour[width + 6]);
        assert!((share - 0.875).abs() < 0.01, "{share}");
    }
}
