# Implementation notes

## Preserve ttfx semantics, not terminal machinery

`ttfx` already exposes `Effect::build` and `Effect::next_frame`. Calling those APIs directly preserves effect selection, seeded RNG, anchors, canvas sizing, and the 120 Hz virtual clock. A terminal process, PTY, libghostty, or a terminal state machine would only reinterpret a complete frame that ttfx already computed.

The remaining VT parser is intentionally narrow: cursor positioning, erase, line movement, UTF-8 symbols, and true-color SGR. It places every emitted symbol in one cell because that is ttfx's layout invariant. Applying a general terminal Unicode-width table would change effect geometry.

## Separate simulation from presentation

The application advances ttfx at a fixed 120 Hz and makes the newest changed frame eligible for presentation at up to 120 Hz.

Presentation has three independent gates:

- content actually changed;
- the 120 Hz deadline passed;
- the compositor sent the previous `wl_surface.frame` callback and released the SHM slot.

This keeps effect timing identical while avoiding redundant rasterization and commits.

## Let Wayland own display geometry

One `wlr-layer-shell` overlay is bound to each `wl_output`. All edges are anchored, size is compositor-selected, layer is `Overlay`, exclusive zone is `-1`, and keyboard interactivity is `Exclusive`. Configure and scale events are the only geometry authority.

The largest configured output determines the shared ttfx cell grid. Every output renders that same frame centered in its own buffer. Buffer scale controls physical raster dimensions, so an 18 pt-equivalent font remains the same logical size on HiDPI outputs.

## Keep hot-path ownership explicit

The animation owns one mutable cell vector. The VT parser fills it in place. Each output owns one persistent SHM buffer and one last-presented cell snapshot. The snapshot costs roughly 96 KiB at the benchmark's 182×45 grid but avoids rewriting a 56.25 MiB 5K buffer when only a small cell region changed. The rasterizer owns a glyph bitmap cache keyed by character and scale; no frame-sized image copy sits between stages.

A stable change bit from the VT parser rejects completely unchanged engine output without a second full-grid hash. Catch-up simulation retains only the newest VT frame and defers parsing until a surface is ready to present. The overlay appears opaque with its first frame already drawn, and clipped cell glyphs make incremental redraw byte-identical to a full-frame oracle, and a full-surface Wayland opaque region lets the compositor skip blending the desktop underneath. Rasterization occurs only when a surface can immediately attach and commit its buffer.

## Signals are part of dismissal

SIGINT, SIGTERM, SIGHUP, and SIGQUIT set an atomic dismissal flag. The normal event loop then exits at once, drops Wayland resources, and restores Hyprland cursor visibility. An abrupt default signal handler would bypass the cursor guard.

## skyfall: the frame budget

`SKYFALL_PROFILE=1` with `--headless --effect skyfall` prints each stage's mean and 99th-percentile time. Measure before optimising: the obvious suspects were often not the cost.

Composing and upscaling into the SHM canvas is the floor, at about 2.4 ms a 1080p frame on a 2011 i5-2400S. The full-resolution canvas has to be written every frame, because vector lines are drawn into it, so this pass is store bandwidth, not arithmetic. Writing each doubled pixel as one 8-byte store gave the largest single gain.

The default x86-64 target has no SSE4.1, so `f32::floor`, `round`, `trunc` and `rem_euclid` are libm calls. In per-pixel and per-star loops, use casts on values known to be in range instead. A branch in the per-pixel loop, even a predictable one like the luma cap, kept it from vectorising. The branchless cap, `min(1, cap / luma)`, made the whole compose pass about 1.8 times faster.

A `std::thread::scope` allocates even when it spawns nothing, and each spawn allocates, so a frame uses one scope (cloud bands, a barrier, then compose bands under shared locks), and a single-band frame uses none. `tests/alloc.rs` holds steady frames to zero allocations on one thread. Waking the scoped threads each frame is the p99 tail: about 1.6 ms on the i5-2400S.

Clouds redraw one row in four each frame. The staleness this leaves came mostly from the domain warp's drift, then the camera's pitch near the horizon, and least from the wind. This was measured by comparing a frame drawn interlaced at a 60 Hz present rate with a fresh scene drawing every row at the same moment. Measure it again that way before changing any cloud speed or the phase count.

## skyfall: what the terrain costs

From a low eye, far ground cells are slivers a fraction of a pixel tall, so a clipmap sized by
lateral detail puts most of its cells where nobody can see their shape. Per-cell overhead,
not pixels, is the fill's cost: give the levels near the ship a small reach.

Measure a knockout before keeping a change. Filling the open sea changed the frame by at most
3 levels in 255, yet it was a third of the fill, so compose paints the sea with a flat sea
face's colour instead. Sub-pixel top edges were half of what was left. Precomputed edge slopes,
the occlusion line skipping whole grid rows, and culling lines behind ridges each bought little.

The front-to-back test compares depth codes with a painter's reference, scored from the
painter's side, so holes count. Colours blend at sub-pixel edges by design and cannot match.
A view must put land where rays cross several cells of a walked line, or the order within a
line goes untested.

The profile's `clouds` stage runs from the frame's start to the barrier, so it includes terrain
vertices and the wait for the slowest band: a "cloud regression" was vertex work landing on one
thread. Phase 1 is a queue now (levels costliest first, then cloud chunks), which balances them.

A grid turned away from the view keeps its lines from converging, but at a low eye both
families then run nearly level and crowd below the thinning gap a few hundred metres out. The
open sea carries the ink thinning removed, as a sheen, so the grid dissolves instead of ending.

## skyfall: what keeps the clouds beautiful

The domain warp folded: at the original push the low and mid layers' warped mapping had a
non-positive Jacobian over about 7% of the plane (`warp_push` x0.45: none). Inside a fold the
texture turns inside out and races as the warp drifts, which reads as clouds "passing through a
gate". A weather field shifting coverage thresholds, and scrolling the interlaced cloud buffer by
whole quarter pixels, both made it worse (deforming shapes, jarring gradients) and were reverted.

Pattern speed in metres a second becomes pixels a second as one over distance, so the horizon
crawls only if the drifts themselves are slow: a low-layer pattern 34 km out at 1 degree needs
under about 50 m/s for 2 px/s at 1080p. Measure with `cloud_motion_table` (ignored test), which
inverts the renderer's own field mapping; the gaze turn cap (13 degrees a second) keeps old
interlaced rows close, with two phases instead of four while it turns.

## skyfall: meteors and ring waves

A ring displacing the sea mesh is invisible past the near grid: the grid thins out a few
hundred metres away and the open sea beyond is flat paint, so heights there change nothing on
screen. Rings read because their crests are also drawn as lines on the sea, lit by height in
the mood's water colour (the pulse colour is kept dark for the grid, and was invisible).

A ring rocks the ship only if it is a wave the hull answers. A 90 m wave at 32 m/s (2.8 s)
averages out along a 140 m hull and is filtered by its 6.5-10.5 s periods; deep water carries a
150 m wave at about 15 m/s (10 s), near the roll period. Head-on, bow and stern sit half a
wavelength apart and heave cancels; impacts land on the eye's resting bearing, about 50 degrees
off the bow, where they roll and heave it.

Object pixels are capped per mood at or under the mood's own band (night 0.5 over a small area,
dawn 0.645, gloaming 0.55): a dense splash covers enough pixels to move p99.99. Wu-line sparks
and trails are not under that cap.

## skyfall: the ocean strike, seen

Open sea is painted by compose, never filled, so a ring displacing the mesh changed only the
wireframe's line positions: on the frame, almost nothing. Sea cells a ring passes through are
now filled, in open sea's own painted colour (its line-ink sheen included: filling with the
plain face colour read as a dark hole), lit by the ring's height and slope towards the sun.
Measure rings with `SKYFALL_RINGS=0`, which keeps the ship riding them so the frame is the same
but for the sea: a pair 10 s after a 600 m strike differs over about 2% of a gloaming frame.

Looking out to sea raises a mood's mean luma by itself: the dark mountains leave the frame. At
gloaming the mean goes from 16.5% at rest to 19% at 25-40 degrees to starboard, dawn from 23%
to 29%, with no meteor at all; pitching the eye down does little.

Decided: a mood's mean luma may run over its band while the eye faces open sea (an ocean strike
turns it there); the peak and max caps stay hard. The luma gates in tests/cli.rs look from rest.

Spray carries by its size: quadratic drag (k |v| v / r) stalls fine drops and lets blobs fly,
so whether drops reach the ship is the strike's range and size, not a rule. A Wu line blends
towards its colour by coverage, so capping a line's colour caps every pixel it touches.

## skyfall: virga

Rain shafts hang from the low layer's base, about 5 degrees up: lower, and the mountains hide
them wherever the eye rests. Drawn in the sky's own colour they vanish; they show as slate
against the bright horizon and glow towards the sun. Which places rain is a hash of cells in
the low layer's own drifting field: a coarse sample of a smooth field was nearly constant
across a view, so it gated all or nothing. A row's shafts are the row above's shifted by the
trail, so each band works out one table of columns and a pixel only fades it and samples the
streaks: that took virga from about 0.35 ms of the cloud stage to 0.08.

Headless frames were not byte-stable from run to run (fixed at M6): draw_lines skipped a
segment whose ends and middle were hidden, judged only for points inside the drawing band, so
whether the pixels between were drawn depended on where the timing-cut bands fell. Any shortcut
a band takes must give the same pixels whatever the cut; `band_cuts_never_change_a_frame`
renders every tick at 1 and 4 threads and compares. Probing it: final buffers equal but canvas
not, then vertex hashes equal, pointed at the drawing step.

With SKYFALL_PROFILE on, a frame also times each cloud layer and the sun on their own: about
4.5 ms of extra work a frame on the i5-2400S. Compare the `frame` stage, not the harness's
render time, when profiling.

Steam puffs were 90% of the splash's drawing (a quarter of a millisecond here, more than a
millisecond on the i5-2400S at p99 x5): big soft discs blended per pixel, with a roll-turned
depth lookup each. Drawn at half resolution, one falloff and one depth look per 2x2 block, they
cost half.

## skyfall: shelved, a silhouette-first cloud pass

Working out the terrain's silhouette first and drawing clouds only above it was measured, not
built: at rest solid terrain hides 15.6% of the sky pixels (55% of the low layer's band, where
it costs most), out to sea 1.0% (`silhouette_probe`). On the i5-2400S that is about 0.25 ms of
frame at rest and nothing facing the sea, against a previous-frame silhouette's staleness at
its edges. Compose does skip sky work behind solid terrain, exactly, from the current fill.

## skyfall: the bow slams

A ring wave about a hull's length long lifts bow and stern together, so pitch from bow minus
stern barely moved; the forward half's slope (bow minus middle) carries it. A slam is a bow
that rose clear and comes back down fast relative to the water under it. Thresholds came from
the two populations: ten calm minutes at most 2.2 m clear and 1.9 m/s back in, strikes 300-450 m
ahead 4.6-6.7 m and 5.1-7.9 m/s; set at 3 m and 3 m/s. Calm is guarded by both together:
lowering either alone left calm quiet.

## skyfall: M6, profiled

samply works on the development box once `kernel.perf_event_paranoid` is 1 or lower. Build an
unstripped release with line tables (`CARGO_PROFILE_RELEASE_STRIP=false
CARGO_PROFILE_RELEASE_DEBUG=line-tables-only`), pin it to one CPU so the profile is total work,
and resolve leaf addresses through `addr2line -i` to see inlined lines (`upstream/hotprof.sh`).

- `f32::max` and `f32::min` must handle NaN in either operand, so on x86 each costs several
  instructions more than one `maxss`. In the per-pixel dither they were about a tenth of a
  sea-facing frame. `if v > floor { v } else { floor }` gives the same bytes, NaN still going to
  black, and the single-thread frame took 7% less work. Look for the same pattern in other
  per-pixel loops.
- A row of open sea composes to eight values, one per dither lane.
- Lines skip grid rows whose visible vertices all lie outside the band.
- Together the frame took 12-15% less time on four threads, byte-identical (`upstream/identical.sh`
  compares last frames; its control, m54 against m55, does differ).
- The four-thread tail is not frame content: one pinned thread has p99 1.15 times its average,
  four threads 1.7-1.8 times. Leaving a core free (three threads) did not shorten the tail. A
  persistent pool woken by a condvar was benchmarked against a scope per frame (3 spawns, a
  barrier, 2 ms of work): median overhead 0.17-0.23 ms against 0.27-0.43 ms, but p99 3.6-4.0
  ms against 2.9-3.2 ms. Not worth its lifetime-erasing unsafe code.
- `SKYFALL_PROFILE_CSV=file` writes every profiled frame, for finding what the slow frames
  spend (`upstream/spikes.py`).

## skyfall: the cove (M5.6)

The world has a compass (x east, z north; azimuths clockwise from north) and a cove
(`world.rs`): land from a north-west headland round through north to a south-east one,
defined by bearing from the cove's centre (the shore's distance, cliff height, how much cliff,
how high the land behind rises), with headlands tapering out to sea. The ship rounds an
ellipse at 2 knots, 850-1430 m from the nearest shore (tuned with a Python mirror of the
geometry, `upstream/cove.py`, before the Rust test), and the eye rests on a world bearing
between north and east-north-east. Facing open sea fell from 24% of the time to 2.7%
(`open_sea_share_probe`).

- Rounding the cove the ship heads every way across the swell. Heading into it, the bow
  lifts as high as a ring wave lifts it (calm 4.1 m clear and 4.1 m/s back in, against
  strikes from 3.9 m), so the thresholds no longer separated the two populations. A slam
  now also needs a ring wave under the bow; the swell alone can never slam.
- A test injecting at a place passed while the injection silently failed (a hook-placed strike
  had one try, and its path hit the land): four placements gave identical numbers. Identical
  results across different inputs mean the input never arrived.
- Ring visibility thresholds came with the old ship closing on the strike at 10 m/s; at 2 knots
  the same picture needs the strike at 400 m. Both sides were re-measured (shaded ring faces
  2.2%, crest lines alone 1.1%) before keeping the 1.5% threshold.
- From the north-west radiant, cove strikes cross the land: they come in steeper than the open
  sea's (11-26 degrees), their path checked at 48 points to clear the ground by 150 m, and
  they try up to 8 bearings or paths. The south's one-in-ten is drawn once per strike, not
  per try, or the open sea (which always succeeds) takes more than its share.

## skyfall: sky, spray and land (M5.6, later stages)

- A new cloud layer kept the old ones' look by synthesising its fields from its own generator
  after theirs; with it off, every frame was byte-identical to before (`identical.sh`).
- A point light in the cloud lighting falling as the square of reach^2/(reach^2 + d^2) lit 38%
  of a view; a Gaussian cut where it adds under a level keeps it local. Drawing every cloud
  row while a light was on cost 1.2 ms a frame (development box) through an ocean meteor's
  approach, and a band of rows round the light did not help: a light near enough to matter
  covers the whole sky. Lights draw with the interlace, a soft glow a frame behind on
  alternate rows.
- Per-vertex work every frame adds up: classifying the land's cover per visible vertex
  doubled the vertex stage (+0.4 ms). The ship moves slowly, so the cover is worked out once
  as ground enters the store (startup 37 to 107 ms), and the vertex stage is as before.
- The deck costs about 0.3 ms a frame (development box) in the runs that have it, but about
  1.45 ms on the i5-2400S: four layers' worth of texture lookups hurt more there than the
  development box suggests. An empty-block table (exact) and lookups at every other column
  took the deck from 2.3 to 1.3 ms on one thread.
- The band-cut flake (`band_cuts_never_change_a_frame` failing in debug about one run in
  three, since 99e3bd8's cliffs) was real. The terrain fill's occlusion takes a nearer face's
  top as covering everything below it in its column, which the unfilled open sea can make
  untrue. Each band started its occlusion fresh at its own first row, so one half pixel
  (turned view, tick 520, row 200) came out by where its band began. Random cut sweeps never
  hit it; placing a band boundary on each row near the pixel did (`boundary_sweep_probe`),
  and comparing the frame's buffers (`buffer_cut_probe`) put it in the terrain colour. Fixed
  by each band replaying the faces above it for occlusion only (no colour, no writes), as one
  band does: the fill costs about a quarter more, frames 3-7% (development box). An exact
  occlusion (cover grows only from runs that reach it) doubled the fill. A test forces the
  cut that failed.
- The allocation test failed once under load: the test harness's own thread allocates when it
  prints "has been running for over 60 seconds". It now counts only the measuring thread.

## celestial: the stars (M5.7)

- The stars are the Yale Bright Star Catalogue (5th revised) as NASA HEASARC serves it, a US
  Government Work; `src/celestial/data/NOTICE` has the address and the file's sha256. No HYG
  and no Stellarium data: their licences or provenance would follow the table into the fork.
- `data/gen_stars.py` packs the 2887 stars to V 5.5 into 8 bytes each (23 KB), brightest first,
  so a drawing budget is a prefix. Quantisation is 0.0055 degrees in right ascension, well
  under a pixel. Proper motion is left out.
- The figures are our own chains of Bayer letters, resolved to table indices by the generator,
  which aborts on a name it cannot find. The catalogue's names carry Flamsteed numbers
  (`13Alp Ari`) and component digits (`Gam2Ari`): a letter without a digit takes the brightest.
- Per frame there is no per-star trigonometry: `places` precesses to unit vectors (once a day
  is plenty), and `Horizon` turns each with nine multiplications.

## skyfall: the real sky (M5.7)

- The stars are the catalogue's, where they stand for the observer at the instant, among
  19,000 fainter random stars on the celestial sphere, kept more often near the galactic
  plane. The faint stars turn with the real ones: a field fixed to the screen's world drifts
  against the constellations at 15 degrees an hour. The faint count matches the old field's
  density in view (about 1,500 stars in the view cone, 700 to 780 pixels); the catalogue alone
  left about 240 star pixels a frame.
- Live runs take the time now and the time zone's place (`--location LAT,LON` and
  `SKYFALL_TIME` override); headless runs and tests keep a fixed reference (Sydney,
  2026-12-18 13:00 UTC), so dumps compare across builds. A test pins Acrux and Sirius there to
  places worked out apart from this code.
- The sun keeps the mood's height but takes the real day's bearing: where it sets for night
  and gloaming, where it rises for dawn (about 242 and 118 degrees in a Sydney December). The
  rest view looks north-north-east, so the sun is now behind the eye there. At night the land
  is shaded by the mood's own light instead (`land_sun`): lit from the real bearing, its faces
  toward the eye read much brighter than the old dark night, and the user chose the old look.
- Keeping 22,000 stars current costs 0.007 ms a frame: each star is worked out again once a
  half-second, a share of them each step. Working them all out at once cost 0.19 ms every
  thirtieth frame, 40% of it in `atan2`.
- Drawing them: walking all 21,887 slots cost 0.14 ms a frame though only about 1,500 are near
  the view. They are sorted into 64 compass sectors once a refresh cycle, and a frame visits
  only the sectors its view cone reaches (a circle of radius w about the axis at pitch p spans
  asin(sin w / cos p) of azimuth, or all of it once it takes in the pole): 2,760 stars visited,
  0.021 ms. Tests check that neither the sectors nor the cone ever drop a star the projection
  would put on the frame; each goes red when narrowed.
- Stars brighter than magnitude 1.5 (about twenty, planets apart) are soft 3x3 points at sRGB
  52 to 72 and twinkle a quarter as deep; 1.5 to 2.0 are crosses, so Gacrux heads the Cross.
- The constellation figures (the zodiac, the Cross, the Pointers) are Wu lines through the
  stars' own pixel rows, so the clouds and the horizon fade treat them as stars; at about 7%
  luma they are faint, and long thin lines read more as geometry than as figures.
- The moon's bright limb is worked out from vectors, not from Meeus's position angle: the sun's
  direction laid along the sky at the moon, on the local right and up. A test checks it against
  chi less the parallactic angle (48.5, 14.1) to 3 degrees; mirroring it goes red.
- Planets are five more star slots after the faint field, worked out hourly. A test only at
  the reference midnight let a three-day error through: Jupiter and Saturn, the planets up then,
  barely move in three days. Checked over a year at 20:30, midnight and 04:30, every planet is
  seen, Mercury and Venus included, and the error goes red.
- The Milky Way's glow at the brief's 1-2% luma is invisible in a sheet; a frame minus the same
  frame from a glow-off build, times 20, is how to see where it lies. The band's own falloff from
  the core left the Cross's stretch at a third of the peak, so the table holds its square root.
- Drawing the glow first cost +0.43 to +0.65 ms a frame: an asin and an atan2 for each of 8,500
  grid cells, and two bilinear blends a pixel. A quarter of the grid's rows a frame and one
  vertical blend a segment (cells with no glow skipped) brought it to +0.19 to +0.28 ms.
- The moon and the Cross are never closer than about 48 degrees with both well up on a dark
  night (a year's search from the reference), so a frame holding both, the Milky Way and the
  core overhead needs a chosen night: the reel keeps 2027-07-12, local midnight at Sydney.
- A cloud cover offset of -1 still left 1% of the sky clouded, in small dark specks; -2 clears
  it, so MAX_COVER_SHIFT is 2.0.
- With the moon at full value plus its halo and the glow, the reel's peak luma reached the
  night cap (35.045%, the dither's half step over): objects belong under the cap, not on it.

## skyfall: the deck's cost (M5.8)

- The cirrocumulus deck costs +0.2 to +0.5 ms of clouds on the development box and +0.4 to
  +1.25 ms on the iMac (seed 3, gloaming, three views). Its time is not in its lookups or its
  shading: looking it up every fourth quarter column, shading only even columns, or halving
  lookups at every mip level each moved the development box by about 0.1 ms at most.
- Nor is it the deck texture's size in cache: building the deck from its own half and quarter
  mip levels (512 to 128 and 32 KB) saved nothing on the iMac. The deck stays as it is.

## skyfall: the cove, the glade and the cache line (M5.9, M5.10)

- Facing the cove to the low sun, the moon's glade on the night sea and keeping a terrain
  vertex to one cache line moved the iMac's frame by under 0.3 ms between them (bisected,
  medians of three, 21.2 to 21.5 ms): the glade is skipped where the view cannot reach it.

## skyfall: the run's sea and its king waves (M5.11)

- Each run has its own wind (2-10 m/s, weighted gentle), swell and course. That cost the
  iMac about +0.6 ms at seed 3 (bisected to that one commit: terrain lines +0.3, compose
  +0.3, objects.list +0.27), and nothing with SKYFALL_WIND=default: a fresher sea's content,
  not a regression. The objects.list part was waste, and M6 took it back (below).
- The king wave first cost the iMac about six times what it cost the development box. The
  cause was per-vertex maths, not fill: two cosh/tanh passes per sea vertex across a 490 m
  band. One exp per crest for sech-squared and tanh, half the reach and a height-only path
  took terrain.vertices from 0.61 to 0.56 ms on the development box.
- A king wave's hit on the cliffs read as confetti while it was many small drops; it read as
  pounders once it was a few large soft puffs in a column that surges in under a second,
  hangs, then sinks and drifts. Fewer, larger puffs drew in 0.40 ms (development box) against
  0.27 for the drops. Puff fill scales about 3.3 times onto the iMac (1.31 ms).
- Everything a break draws takes the foam's grey, held under 0.92 of the mood's luma cap, so
  overlapping layers cannot pass it. The shore's foam surge under a king wave had run at the
  full foam's 39% at night before it got the same grey.
- Delivery builds must be x86-64-v2 from a clean worktree at the exact commit, each in its
  own target directory: a baseline build once cost a false +0.4 ms on the iMac, and two
  worktrees sharing a target directory once gave two builds the same bytes. Built this way
  the binaries are reproducible (the same commit gave the same sha days apart), which is
  what made the iMac bisect trustworthy.

## skyfall: shallow meteors and their trains (M6)

- A skip (grazing the upper air 200-280 km off, swelling for about a second at its lowest,
  climbing back out) and a breakup (5-15 fragments over the cove, a few falling to the
  water). The eye rests towards the land with the open sea behind it, so in view "into the
  sea" is the cove's water; fallers splash only 150 m or more out from the shore, in their
  own pool, never the strikes' splashes or rings.
- Put into the notable events' mix, they displaced events that turn the eye, and the low
  sun's share on screen rose past the test's 40% cap, to 45%. They come on their own clock and draw on their
  own random stream (also when the reel or the hook spawns them), and take the last free
  event slot, so every other event, and every look, is as it was: tested event for event.
- A Wu line blends towards its colour by coverage, so a train fading towards black drew
  darker than the sky. Meteors' streaks are now a lighten-only line: a channel moves towards
  the line's only where that is brighter. Tested: drawn every tenth of a second, no meteor
  leaves a pixel darker than the same frame without it. The ocean meteor's glint dashes and
  wake, and the rings' crests, still fade towards dark over the water; left for review.

## skyfall: frame time, quality and monitors (M6)

- Whitecaps are hashed from a grid all round the eye, and every live cap worked out the
  sea's slope before being placed; most were behind the eye. A point is not placed only when
  it is behind the eye, and its depth is linear in height, so a cap behind the eye at 0.5 m
  and at 50 m is behind at every height between, and now skips its slope: the same list item
  for item, objects.list 1.12 to 0.67 ms on the iMac.
- The iMac's slow frames are whole-machine stalls (every stage slower at once, at no
  frame-index pattern) and, in long back-to-back runs, its own heat: 80-83 C within a minute,
  clocks about a fifth down. Thinning the sky saves about 0.2 ms there and cures nothing.
- So adaptive quality treats each cut (the deck, whitecaps, king breaks) as a trial: kept only
  if, once in full effect, the overrun rate fell to two thirds or less and the mean frame work
  by 0.5 ms or more; otherwise undone, backed off and held. It runs only live; headless runs
  stay the same on any machine unless SKYFALL_QUALITY asks.
- SKYFALL_PACE=30 paces a headless run like a live one (each frame sleeps out its slot; the
  scene keeps wall time). On the development box, paced frames took 19 ms against 7 ms back
  to back: sleeping between frames costs warm caches, thread wake-ups and clocks. A paced run,
  not a back-to-back one, is the test of what live will see.
- One scene draws on every monitor, each at its own size: each size has its own target (its
  buffers and the clouds' rows kept between frames), so outputs never disturb each other.
  Quality judges a tick's work over every output together. SKYFALL_OUTPUTS=WxH,WxH tests it
  headless: each output's frame is byte for byte that size drawn alone.
- rustfmt on an upstream file (wayland.rs, main.rs) rewraps upstream code; only skyfall's
  files are formatted, and upstream hunks are written formatted by hand.

## skyfall: toward 60 fps on the i5-2400S (ideas, none measured)

The i5-2400S runs skyfall at an even 30 fps through the pacer (about 17 ms a frame after M3.5;
its terrain runs about 3.7 times slower than the development box's). Candidates for after M5,
each to be measured before it is kept:

- Draw far land lines (beyond a few kilometres) into the half-resolution buffer, upscaled with
  the scenery, instead of at full resolution.
- If the ship's bow is ever drawn, skip the near-sea lines and faces it hides.
- Merge sub-pixel-tall far cells: when a grid line's rows sit less than a pixel apart on
  screen, fill two cells as one quad.
- Reuse the far terrain's fills between frames when the view has moved less than a tenth of
  a pixel, reprojecting by the pitch and roll change.
- Crest-only sub-pixel edges by default, if the lateral crawl is acceptable.
- Cut lines by depth earlier: test a whole grid line's span against the occlusion line
  before stepping its segments.
- Already measured and dropped: a branch-free loop for near-axis lines (no gain on either
  machine); fills moved into phase 1 (phase 2 already balanced). Kept for the iMac's own
  package: `-C target-cpu=x86-64-v2`, about 5% (more at p99).
