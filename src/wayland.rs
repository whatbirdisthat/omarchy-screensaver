use std::{
    num::NonZeroU32,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow};
use signal_hook::{
    consts::{SIGHUP, SIGINT, SIGQUIT, SIGTERM},
    flag,
};
use smithay_client_toolkit::{
    compositor::{CompositorHandler, CompositorState, FrameCallbackData, Region},
    delegate_registry,
    dispatch2::Dispatch2,
    output::{OutputHandler, OutputState},
    reexports::{
        calloop::EventLoop,
        calloop_wayland_source::WaylandSource,
        protocols::wp::{
            commit_timing::v1::client::{wp_commit_timer_v1, wp_commit_timing_manager_v1},
            presentation_time::client::{wp_presentation, wp_presentation_feedback},
        },
    },
    registry::{ProvidesRegistryState, RegistryState},
    registry_handlers,
    seat::{
        Capability, SeatHandler, SeatState,
        keyboard::{KeyEvent, KeyboardHandler, Keysym, Modifiers, RawModifiers},
        pointer::{AxisScroll, PointerEvent, PointerEventKind, PointerHandler},
    },
    shell::{
        WaylandSurface,
        wlr_layer::{
            Anchor, KeyboardInteractivity, Layer, LayerShell, LayerShellHandler, LayerSurface,
            LayerSurfaceConfigure,
        },
    },
    shm::{
        Shm, ShmHandler,
        slot::{Buffer, SlotPool},
    },
};
use wayland_client::{
    Connection, QueueHandle, WEnum,
    globals::{GlobalList, registry_queue_init},
    protocol::{wl_keyboard, wl_output, wl_pointer, wl_seat, wl_shm, wl_surface},
};

use crate::{
    engine::{Animation, FRAME_RATE},
    pacing::{CLOCK_MONOTONIC, Pacer, Present, Timing, Truth},
    options::Options,
    raster::{Damage, Rasterizer},
    skyfall::Scene,
    vt::Cell,
};

const NAMESPACE: &str = "org.omarchy.screensaver";

/// What a surface presents: a text effect's cell grid, or a scene that draws its own pixels.
enum Frame<'a> {
    Cells {
        cells: &'a [Cell],
        cols: i32,
        rows: i32,
    },
    Scene(&'a mut Scene),
}

#[derive(Clone, Copy)]
enum KeyboardTransition {
    FocusLeft,
    KeyPressed,
}

impl KeyboardTransition {
    const fn dismisses(self) -> bool {
        matches!(self, Self::KeyPressed)
    }
}

struct OutputSurface {
    output: wl_output::WlOutput,
    layer: LayerSurface,
    width: i32,
    height: i32,
    scale: i32,
    configured: bool,
    dirty: bool,
    frame_ready: bool,
    buffer: Option<Buffer>,
    buffer_size: (i32, i32),
    rendered_cells: Vec<Cell>,
    rendered_grid: (i32, i32),
    opaque_region: Option<(i32, i32)>,
    /// This surface's last frame callback: the pacer learns from each surface's own gaps.
    last_callback: Option<Instant>,
    /// The earliest its next commit may go (`SKYFALL_PRESENT=hold`), and a finished render
    /// waiting for it: its damage, and when it finished.
    commit_after: Instant,
    held: Option<(Damage, Instant)>,
    /// Commits so far, to pair each one's presentation with its frame callback.
    commits: u64,
    /// The display sequence number its last frame was presented at.
    last_seq: Option<u64>,
    /// Its latest frame callback and its latest presentation, each as the commit it answered
    /// and when (CLOCK_MONOTONIC ns), kept until the other one for the same commit comes.
    done: Option<(u64, i64)>,
    shown: Option<(u64, i64)>,
    /// With `timed`: its commit timer, its commits' timing from presentation feedback, and
    /// its latest commit's not-before time, as the commit it went with and when (ns).
    timer: Option<wp_commit_timer_v1::WpCommitTimerV1>,
    timing: Timing,
    stamp: Option<(u64, i64)>,
}

impl OutputSurface {
    fn matches(&self, surface: &wl_surface::WlSurface) -> bool {
        self.layer.wl_surface() == surface
    }

    /// Drops a held render whose size or scale is stale: it was never committed, so no frame
    /// callback is coming for it, and the surface renders afresh.
    fn drop_held(&mut self) {
        if self.held.take().is_some() {
            self.frame_ready = true;
            self.dirty = true;
        }
    }
}

/// The presentation feedback asked for with one commit.
struct Feedback {
    surface: wl_surface::WlSurface,
    /// Which of its surface's commits this was, and when it went (CLOCK_MONOTONIC ns).
    commit: u64,
    committed: i64,
    /// Whether `hold` delayed the commit.
    held: bool,
    /// Its not-before time (`timed`), ns.
    stamp: Option<i64>,
}

impl Dispatch2<wp_presentation_feedback::WpPresentationFeedback, App> for Feedback {
    fn event(
        &self,
        app: &mut App,
        _: &wp_presentation_feedback::WpPresentationFeedback,
        event: wp_presentation_feedback::Event,
        _: &Connection,
        _: &QueueHandle<App>,
    ) {
        app.feedback(self, event);
    }
}

/// The user data of the bound `wp_presentation` global, which tells its clock.
struct PresentationGlobal;

impl Dispatch2<wp_presentation::WpPresentation, App> for PresentationGlobal {
    fn event(
        &self,
        app: &mut App,
        _: &wp_presentation::WpPresentation,
        event: wp_presentation::Event,
        _: &Connection,
        _: &QueueHandle<App>,
    ) {
        if let wp_presentation::Event::ClockId { clk_id } = event {
            app.truth.set_clock(clk_id);
            let name = if clk_id == CLOCK_MONOTONIC {
                "CLOCK_MONOTONIC"
            } else {
                "NOT CLOCK_MONOTONIC: latencies void"
            };
            eprintln!("skyfall present: clock_id={clk_id} ({name})");
            if clk_id != CLOCK_MONOTONIC && matches!(app.pacer.present(), Present::Timed(_)) {
                eprintln!("skyfall present: timed needs CLOCK_MONOTONIC; keeping wait");
                app.pacer = std::mem::take(&mut app.pacer).presenting(Present::Wait);
            }
        }
    }
}

/// The user data of the commit-timing global and timers, which send no events.
struct NoEvents;

impl Dispatch2<wp_commit_timing_manager_v1::WpCommitTimingManagerV1, App> for NoEvents {
    fn event(
        &self,
        _: &mut App,
        _: &wp_commit_timing_manager_v1::WpCommitTimingManagerV1,
        _: wp_commit_timing_manager_v1::Event,
        _: &Connection,
        _: &QueueHandle<App>,
    ) {
    }
}

impl Dispatch2<wp_commit_timer_v1::WpCommitTimerV1, App> for NoEvents {
    fn event(
        &self,
        _: &mut App,
        _: &wp_commit_timer_v1::WpCommitTimerV1,
        _: wp_commit_timer_v1::Event,
        _: &Connection,
        _: &QueueHandle<App>,
    ) {
    }
}

/// CLOCK_MONOTONIC now, in ns: the clock presentation times are in on Linux, when the
/// compositor's clock_id says so.
fn monotonic_ns() -> i64 {
    let mut now = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: clock_gettime only writes the timespec it is given.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut now) };
    now.tv_sec * 1_000_000_000 + now.tv_nsec
}

/// A global's version, if the compositor offers it.
fn global_version(globals: &GlobalList, interface: &str) -> Option<u32> {
    globals.contents().with_list(|list| {
        list.iter()
            .find(|global| global.interface == interface)
            .map(|global| global.version)
    })
}

struct App {
    registry_state: RegistryState,
    seat_state: SeatState,
    output_state: OutputState,
    compositor: CompositorState,
    layer_shell: LayerShell,
    shm: Shm,
    pool: SlotPool,
    surfaces: Vec<OutputSurface>,
    keyboard: Option<wl_keyboard::WlKeyboard>,
    pointer: Option<wl_pointer::WlPointer>,
    last_pointer: Option<(f64, f64)>,
    rasterizer: Rasterizer,
    animation: Option<Animation>,
    input: String,
    options: Options,
    next_engine_tick: Instant,
    next_present: Instant,
    /// Half-rate pacing on machines that cannot keep up, and when it next lets a render start.
    pacer: Pacer,
    render_after: Instant,
    /// Presentation feedback, when the compositor offers it, and the display's account from it.
    presentation: Option<wp_presentation::WpPresentation>,
    truth: Truth,
    /// Commit timing (`timed` only), when the compositor offers it.
    commit_timing: Option<wp_commit_timing_manager_v1::WpCommitTimingManagerV1>,
    terminated: Arc<AtomicBool>,
    exit: bool,
    failure: Option<anyhow::Error>,
}

/// Installed before the cursor is hidden, so a signal at any point still runs the cursor guard.
pub fn termination_flag() -> Result<Arc<AtomicBool>> {
    let terminated = Arc::new(AtomicBool::new(false));
    for signal in [SIGINT, SIGTERM, SIGHUP, SIGQUIT] {
        flag::register(signal, Arc::clone(&terminated)).context("installing signal handler")?;
    }
    Ok(terminated)
}

pub fn run(input: String, options: Options, terminated: Arc<AtomicBool>) -> Result<()> {
    let connection = Connection::connect_to_env().context("connecting to Wayland")?;
    let (globals, event_queue) =
        registry_queue_init(&connection).context("reading Wayland globals")?;
    let qh = event_queue.handle();
    let mut event_loop: EventLoop<App> = EventLoop::try_new().context("creating event loop")?;
    WaylandSource::new(connection, event_queue)
        .insert(event_loop.handle())
        .context("registering Wayland event source")?;

    let compositor = CompositorState::bind(&globals, &qh).context("wl_compositor unavailable")?;
    let layer_shell = LayerShell::bind(&globals, &qh).context("wlr-layer-shell unavailable")?;
    let shm = Shm::bind(&globals, &qh).context("wl_shm unavailable")?;
    let pool = SlotPool::new(4, &shm).context("creating shared-memory pool")?;
    let presentation = globals
        .bind::<wp_presentation::WpPresentation, _, _>(&qh, 1..=2, PresentationGlobal)
        .ok();
    let present = match Present::parse(std::env::var("SKYFALL_PRESENT").ok().as_deref()) {
        Ok(present) => present,
        Err(error) => {
            eprintln!("skyfall present: {error}; keeping wait");
            Present::Wait
        }
    };
    let commit_timing = match present {
        Present::Timed(_) => globals
            .bind::<wp_commit_timing_manager_v1::WpCommitTimingManagerV1, _, _>(
                &qh,
                1..=1,
                NoEvents,
            )
            .ok(),
        _ => None,
    };
    let present = match present {
        Present::Timed(_) if commit_timing.is_none() || presentation.is_none() => {
            eprintln!(
                "skyfall present: timed needs wp_commit_timing_v1 and wp_presentation; keeping wait"
            );
            Present::Wait
        }
        present => present,
    };
    let version = |interface: &str| {
        global_version(&globals, interface).map_or_else(|| "-".to_owned(), |v| format!("v{v}"))
    };
    eprintln!(
        "skyfall present: mode={} protocols presentation={} commit_timing={} fifo={}",
        present.name(),
        version("wp_presentation"),
        version("wp_commit_timing_manager_v1"),
        version("wp_fifo_manager_v1"),
    );
    let now = Instant::now();
    let mut app = App {
        registry_state: RegistryState::new(&globals),
        seat_state: SeatState::new(&globals, &qh),
        output_state: OutputState::new(&globals, &qh),
        compositor,
        layer_shell,
        shm,
        pool,
        surfaces: Vec::new(),
        keyboard: None,
        pointer: None,
        last_pointer: None,
        rasterizer: Rasterizer::load()?,
        animation: None,
        input,
        options,
        next_engine_tick: now,
        next_present: now,
        pacer: Pacer::logging().presenting(present),
        render_after: now,
        truth: Truth::new(presentation.is_some()),
        presentation,
        commit_timing,
        terminated,
        exit: false,
        failure: None,
    };

    while !app.exit {
        let now = Instant::now();
        let timeout = app
            .next_engine_tick
            .saturating_duration_since(now)
            .min(Duration::from_millis(8));
        // A half-rate render waits for its moment; wake for it on time.
        let timeout = match app.render_after.checked_duration_since(now) {
            Some(wait) if !wait.is_zero() => timeout.min(wait),
            _ => timeout,
        };
        // So does a held commit (`hold`).
        let timeout = match app.next_commit() {
            Some(at) => timeout.min(at.saturating_duration_since(now)),
            None => timeout,
        };
        event_loop
            .dispatch(timeout, &mut app)
            .context("dispatching Wayland events")?;
        app.tick(&qh);
        if let Some(error) = app.failure.take() {
            return Err(error);
        }
    }
    if let Some(scene) = app.animation.as_mut().and_then(|a| a.scene_mut()) {
        scene.report_quality();
    }
    eprintln!("{}", app.pacer.end_line(Instant::now()));
    eprintln!("{}", app.truth.end_line(app.pacer.present()));
    Ok(())
}

impl App {
    fn add_output(&mut self, output: wl_output::WlOutput, qh: &QueueHandle<Self>) {
        if self.surfaces.iter().any(|surface| surface.output == output) {
            return;
        }
        let wl_surface = self.compositor.create_surface(qh);
        let layer = self.layer_shell.create_layer_surface(
            qh,
            wl_surface,
            Layer::Overlay,
            Some(NAMESPACE),
            Some(&output),
        );
        layer.set_anchor(Anchor::TOP | Anchor::BOTTOM | Anchor::LEFT | Anchor::RIGHT);
        layer.set_size(0, 0);
        layer.set_exclusive_zone(-1);
        layer.set_keyboard_interactivity(KeyboardInteractivity::Exclusive);
        layer.commit();
        let timer = self
            .commit_timing
            .as_ref()
            .map(|timing| timing.get_timer(layer.wl_surface(), qh, NoEvents));
        self.surfaces.push(OutputSurface {
            output,
            layer,
            width: 1,
            height: 1,
            scale: 1,
            configured: false,
            dirty: true,
            frame_ready: true,
            buffer: None,
            buffer_size: (0, 0),
            rendered_cells: Vec::new(),
            rendered_grid: (0, 0),
            opaque_region: None,
            last_callback: None,
            commit_after: Instant::now(),
            held: None,
            commits: 0,
            last_seq: None,
            done: None,
            shown: None,
            timer,
            timing: Timing::default(),
            stamp: None,
        });
    }

    /// Gives the pacer the outputs' refresh interval, from their current modes: the longest
    /// among the configured surfaces', or none, to learn it from frame callbacks.
    fn update_refresh(&mut self) {
        let mut refresh = None;
        for surface in self.surfaces.iter().filter(|surface| surface.configured) {
            let current = self.output_state.info(&surface.output).and_then(|info| {
                info.modes
                    .iter()
                    .find(|mode| mode.current && mode.refresh_rate > 0)
                    .map(|mode| Duration::from_secs_f64(1000.0 / f64::from(mode.refresh_rate)))
            });
            refresh = refresh.max(current);
        }
        self.pacer.set_refresh(refresh);
    }

    fn keyboard_transition(&mut self, transition: KeyboardTransition) {
        if transition.dismisses() {
            self.request_dismiss();
        }
    }

    fn request_dismiss(&mut self) {
        self.exit = true;
    }

    fn tick(&mut self, qh: &QueueHandle<Self>) {
        let now = Instant::now();
        if self.terminated.load(Ordering::Relaxed) {
            self.request_dismiss();
            return;
        }
        if let Err(error) = self.ensure_animation() {
            self.failure = Some(error);
            self.exit = true;
            return;
        }
        let frame_duration = Duration::from_secs_f64(1.0 / FRAME_RATE as f64);
        let mut catchup = 0;
        while now >= self.next_engine_tick && catchup < 8 {
            if let Some(animation) = &mut self.animation
                && let Err(error) = animation.advance_deferred()
            {
                self.failure = Some(error);
                self.exit = true;
                return;
            }
            self.next_engine_tick += frame_duration;
            catchup += 1;
        }
        if catchup == 8 && now >= self.next_engine_tick {
            self.next_engine_tick = now + frame_duration;
        }
        let presentation_ready = now >= self.next_present
            && self
                .surfaces
                .iter()
                .any(|surface| surface.configured && surface.frame_ready);
        let changed = if presentation_ready {
            match self
                .animation
                .as_mut()
                .expect("animation exists")
                .rasterize_pending()
            {
                Ok(changed) => changed,
                Err(error) => {
                    self.failure = Some(error);
                    self.exit = true;
                    return;
                }
            }
        } else {
            false
        };
        if changed {
            for surface in &mut self.surfaces {
                surface.dirty = true;
            }
        }
        self.present_dirty(qh, false);
        self.commit_held(qh);
    }

    fn ensure_animation(&mut self) -> Result<()> {
        let Some((cols, rows)) = self
            .surfaces
            .iter()
            .filter(|surface| surface.configured)
            .map(|surface| {
                let (width, height) = (
                    surface.width * surface.scale,
                    surface.height * surface.scale,
                );
                self.rasterizer.grid_size(width, height, surface.scale)
            })
            .max_by_key(|(cols, rows)| i64::from(*cols) * i64::from(*rows))
        else {
            return Ok(());
        };
        let cols = if self.options.cols > 0 {
            self.options.cols
        } else {
            cols
        };
        let rows = if self.options.rows > 0 {
            self.options.rows
        } else {
            rows
        };
        match &mut self.animation {
            Some(animation) => animation.resize(cols, rows)?,
            None => {
                let mut animation =
                    Animation::new(self.input.clone(), self.options.clone(), cols, rows)?;
                // The overlay is opaque from its first commit, so that commit needs the first frame on it.
                animation.advance()?;
                self.animation = Some(animation);
            }
        }
        Ok(())
    }

    fn present_dirty(&mut self, qh: &QueueHandle<Self>, force: bool) {
        let now = Instant::now();
        if !force && (now < self.next_present || now < self.render_after) {
            return;
        }
        let Some(animation) = &mut self.animation else {
            return;
        };
        let (cols, rows) = (animation.cols(), animation.rows());
        let mut rendered = false;
        for surface in &mut self.surfaces {
            if !surface.configured
                || !surface.dirty
                || !surface.frame_ready
                || surface.held.is_some()
            {
                continue;
            }
            let frame = if animation.is_scene() {
                Frame::Scene(
                    animation
                        .scene_mut()
                        .expect("a scene animation has a scene"),
                )
            } else {
                Frame::Cells {
                    cells: animation.cells(),
                    cols,
                    rows,
                }
            };
            // A forced render (a configure, a new scale) commits at once.
            let commit_after = if force { now } else { surface.commit_after };
            let started = Instant::now();
            let damage = present_surface(&mut self.pool, &mut self.rasterizer, surface, frame);
            let presentation = self.presentation.as_ref();
            let presented = damage.and_then(|damage| {
                let Some(damage) = damage else {
                    return Ok(false);
                };
                self.pacer.rendered(started.elapsed());
                // With `hold`, a half-rate render that finished early is committed later;
                // with `timed`, once the display has answered the last commit.
                let finished = Instant::now();
                let unanswered = surface.timing.waits(&self.pacer, monotonic_ns());
                if finished < commit_after || unanswered.is_some() {
                    surface.held = Some((damage, finished));
                } else {
                    let pacer = &mut self.pacer;
                    commit_surface(
                        &self.compositor,
                        presentation,
                        pacer,
                        surface,
                        qh,
                        damage,
                        false,
                    )?;
                    let since = surface.last_callback.map(|at| at.elapsed());
                    self.pacer.committed(since, Duration::ZERO);
                }
                Ok(true)
            });
            match presented {
                Ok(did_render) => rendered |= did_render,
                Err(error) => {
                    self.failure = Some(error);
                    self.exit = true;
                    return;
                }
            }
        }
        if rendered {
            self.next_present = now + Duration::from_secs_f64(1.0 / FRAME_RATE as f64);
        }
    }

    /// The earliest moment a held render may be committed, for the event loop to wake at: an
    /// answer from the display (`timed`) wakes it sooner.
    fn next_commit(&self) -> Option<Instant> {
        let (now, ns) = (Instant::now(), monotonic_ns());
        self.surfaces
            .iter()
            .filter(|surface| surface.held.is_some())
            .map(|surface| match surface.timing.waits(&self.pacer, ns) {
                Some(left) => surface.commit_after.max(now + left),
                None => surface.commit_after,
            })
            .min()
    }

    /// Commits each held render whose moment has come and, with `timed`, whose surface's last
    /// commit the display has answered.
    fn commit_held(&mut self, qh: &QueueHandle<Self>) {
        let now = Instant::now();
        for surface in &mut self.surfaces {
            if now < surface.commit_after
                || surface.timing.waits(&self.pacer, monotonic_ns()).is_some()
            {
                continue;
            }
            let Some((damage, finished)) = surface.held.take() else {
                continue;
            };
            let presentation = self.presentation.as_ref();
            let pacer = &mut self.pacer;
            if let Err(error) = commit_surface(
                &self.compositor,
                presentation,
                pacer,
                surface,
                qh,
                damage,
                true,
            ) {
                self.failure = Some(error);
                self.exit = true;
                return;
            }
            let since = surface
                .last_callback
                .map(|at| now.saturating_duration_since(at));
            let held = now.saturating_duration_since(finished);
            self.pacer.committed(since, held);
        }
    }

    /// The display's account of one commit: presented (when, at which vblank) or discarded.
    fn feedback(&mut self, feedback: &Feedback, event: wp_presentation_feedback::Event) {
        match event {
            wp_presentation_feedback::Event::Presented {
                tv_sec_hi,
                tv_sec_lo,
                tv_nsec,
                refresh,
                seq_hi,
                seq_lo,
                flags,
            } => {
                let secs = (u64::from(tv_sec_hi) << 32 | u64::from(tv_sec_lo)) as i64;
                let at = secs * 1_000_000_000 + i64::from(tv_nsec);
                let seq = u64::from(seq_hi) << 32 | u64::from(seq_lo);
                let flags = match flags {
                    WEnum::Value(kind) => kind.bits(),
                    WEnum::Unknown(bits) => bits,
                };
                let mut seqs = None;
                let mut offset = None;
                if let Some(surface) = self
                    .surfaces
                    .iter_mut()
                    .find(|surface| surface.matches(&feedback.surface))
                {
                    seqs = surface.last_seq.map(|last| seq.saturating_sub(last));
                    surface.last_seq = Some(seq);
                    let latest = feedback.commit == surface.commits;
                    surface.timing.presented(latest, at, refresh);
                    match surface.done {
                        Some((commit, done)) if commit == feedback.commit => {
                            offset = Some(at - done);
                        }
                        _ => surface.shown = Some((feedback.commit, at)),
                    }
                }
                let latency = (at - feedback.committed) as f64 / 1e6;
                self.truth
                    .presented(seqs, refresh, flags, Some(latency), feedback.held);
                if let Some(offset) = offset {
                    self.truth.offset(offset as f64 / 1e6);
                }
                if let Some(stamp) = feedback.stamp {
                    self.truth.shown_after_stamp((at - stamp) as f64 / 1e6);
                }
            }
            wp_presentation_feedback::Event::Discarded => {
                self.truth.discarded(feedback.held);
                if let Some(surface) = self
                    .surfaces
                    .iter_mut()
                    .find(|surface| surface.matches(&feedback.surface))
                {
                    surface.timing.discarded(feedback.commit == surface.commits);
                }
            }
            _ => {}
        }
    }
}

/// Renders a surface's next frame into its buffer: its damage, or none when nothing changed or
/// the buffer is still the compositor's. The caller commits it, at once or when held.
fn present_surface(
    pool: &mut SlotPool,
    rasterizer: &mut Rasterizer,
    surface: &mut OutputSurface,
    frame: Frame,
) -> Result<Option<Damage>> {
    let width = surface.width * surface.scale;
    let height = surface.height * surface.scale;
    let stride = width * 4;
    if surface.buffer_size != (width, height) {
        surface.buffer = None;
        surface.buffer_size = (width, height);
        surface.rendered_cells.clear();
    }

    let damage = if surface.buffer.is_none() {
        let (buffer, canvas) = pool
            .create_buffer(width, height, stride, wl_shm::Format::Argb8888)
            .context("creating layer buffer")?;
        let damage = raster_surface(rasterizer, surface, canvas, width, height, frame)?;
        surface.buffer = Some(buffer);
        damage
    } else {
        let Some(canvas) = pool.canvas(surface.buffer.as_ref().expect("buffer exists")) else {
            return Ok(None);
        };
        raster_surface(rasterizer, surface, canvas, width, height, frame)?
    };
    surface.dirty = false;
    if damage.is_some() {
        surface.frame_ready = false;
    }
    Ok(damage)
}

/// Attaches a surface's rendered buffer and commits it with its damage, asking for the next
/// frame callback and, where offered, the display's account of the commit; `held` if `hold`
/// delayed it. With `timed` at half rate it asks the compositor not to show the frame before
/// the time its surface's Timing gives, unless that time has passed.
fn commit_surface(
    compositor: &CompositorState,
    presentation: Option<&wp_presentation::WpPresentation>,
    pacer: &mut Pacer,
    surface: &mut OutputSurface,
    qh: &QueueHandle<App>,
    damage: Damage,
    held: bool,
) -> Result<()> {
    surface
        .buffer
        .as_ref()
        .expect("a rendered surface has a buffer")
        .attach_to(surface.layer.wl_surface())
        .context("attaching layer buffer")?;
    update_opaque_region(compositor, surface)?;
    surface
        .layer
        .wl_surface()
        .damage_buffer(damage.x, damage.y, damage.width, damage.height);
    surface
        .layer
        .wl_surface()
        .frame(qh, FrameCallbackData(surface.layer.wl_surface().clone()));
    surface.commits += 1;
    let now = monotonic_ns();
    let mut stamp = None;
    if let Some(timer) = surface.timer.as_ref()
        && let Some(not_before) = surface.timing.not_before(pacer)
    {
        if not_before > now {
            let secs = not_before.div_euclid(1_000_000_000);
            let nsec = not_before.rem_euclid(1_000_000_000);
            timer.set_timestamp((secs >> 32) as u32, secs as u32, nsec as u32);
            stamp = Some(not_before);
        }
        pacer.stamped(stamp.is_none());
    }
    surface.stamp = stamp.map(|at| (surface.commits, at));
    if let Some(presentation) = presentation {
        surface.timing.committed(now);
        let feedback = Feedback {
            surface: surface.layer.wl_surface().clone(),
            commit: surface.commits,
            committed: now,
            held,
            stamp,
        };
        presentation.feedback(surface.layer.wl_surface(), qh, feedback);
    }
    surface.layer.commit();
    Ok(())
}

fn update_opaque_region(compositor: &CompositorState, surface: &mut OutputSurface) -> Result<()> {
    let target = Some((surface.width, surface.height));
    if surface.opaque_region == target {
        return Ok(());
    }
    if let Some((width, height)) = target {
        let region = Region::new(compositor).context("creating opaque region")?;
        region.add(0, 0, width, height);
        surface
            .layer
            .wl_surface()
            .set_opaque_region(Some(region.wl_region()));
    } else {
        surface.layer.wl_surface().set_opaque_region(None);
    }
    surface.opaque_region = target;
    Ok(())
}

fn raster_surface(
    rasterizer: &mut Rasterizer,
    surface: &mut OutputSurface,
    pixels: &mut [u8],
    width: i32,
    height: i32,
    frame: Frame,
) -> Result<Option<Damage>> {
    let (cells, cols, rows) = match frame {
        Frame::Cells { cells, cols, rows } => (cells, cols, rows),
        Frame::Scene(scene) => {
            scene.render(pixels, width, height, surface.scale)?;
            // The buffer no longer holds the cells, so a later text frame must draw in full.
            surface.rendered_cells.clear();
            surface.rendered_grid = (0, 0);
            return Ok(Some(Damage {
                x: 0,
                y: 0,
                width,
                height,
            }));
        }
    };
    let can_update_incrementally = surface.rendered_grid == (cols, rows)
        && surface.rendered_cells.len() == cells.len();
    let damage = if can_update_incrementally {
        rasterizer.render_delta(
            pixels,
            width,
            height,
            cells,
            &surface.rendered_cells,
            cols,
            rows,
            surface.scale,
        )?
    } else {
        rasterizer.render(
            pixels,
            width,
            height,
            cells,
            cols,
            rows,
            surface.scale,
        )?;
        Some(Damage {
            x: 0,
            y: 0,
            width,
            height,
        })
    };
    if damage.is_some() {
        surface.rendered_cells.resize(cells.len(), Cell::default());
        surface.rendered_cells.copy_from_slice(cells);
        surface.rendered_grid = (cols, rows);
    }
    Ok(damage)
}

impl CompositorHandler for App {
    fn scale_factor_changed(
        &mut self,
        _: &Connection,
        qh: &QueueHandle<Self>,
        surface: &wl_surface::WlSurface,
        factor: i32,
    ) {
        if let Some(output) = self
            .surfaces
            .iter_mut()
            .find(|candidate| candidate.matches(surface))
        {
            output.scale = factor.max(1);
            output.layer.wl_surface().set_buffer_scale(output.scale);
            output.drop_held();
            output.buffer = None;
            output.rendered_cells.clear();
            output.dirty = true;
        }
        if let Err(error) = self.ensure_animation() {
            self.failure = Some(error);
            self.exit = true;
        } else {
            self.present_dirty(qh, true);
        }
    }

    fn transform_changed(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_surface::WlSurface,
        _: wl_output::Transform,
    ) {
    }

    fn frame(
        &mut self,
        _: &Connection,
        qh: &QueueHandle<Self>,
        surface: &wl_surface::WlSurface,
        _: u32,
    ) {
        let now = Instant::now();
        let mut gap = None;
        if let Some(output) = self
            .surfaces
            .iter_mut()
            .find(|candidate| candidate.matches(surface))
        {
            output.frame_ready = true;
            gap = output
                .last_callback
                .map(|last| now.saturating_duration_since(last));
            output.last_callback = Some(now);
            // Pair this callback with the presentation of the commit it answered.
            let done = monotonic_ns();
            if let Some((commit, stamp)) = output.stamp
                && commit == output.commits
            {
                self.truth.callback_vs_stamp(done < stamp);
            }
            match output.shown {
                Some((commit, at)) if commit == output.commits => {
                    self.truth.offset((at - done) as f64 / 1e6);
                }
                _ => output.done = Some((output.commits, done)),
            }
        }
        let gate = self.pacer.frame_callback(now, gap);
        self.render_after = gate.render;
        if let Some(output) = self
            .surfaces
            .iter_mut()
            .find(|candidate| candidate.matches(surface))
        {
            output.commit_after = gate.commit;
        }
        self.present_dirty(qh, false);
    }

    fn surface_enter(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_surface::WlSurface,
        _: &wl_output::WlOutput,
    ) {
    }
    fn surface_leave(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_surface::WlSurface,
        _: &wl_output::WlOutput,
    ) {
    }
}

impl OutputHandler for App {
    fn output_state(&mut self) -> &mut OutputState {
        &mut self.output_state
    }
    fn new_output(&mut self, _: &Connection, qh: &QueueHandle<Self>, output: wl_output::WlOutput) {
        self.add_output(output, qh);
    }
    fn update_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {
        self.update_refresh();
    }
    fn output_destroyed(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        output: wl_output::WlOutput,
    ) {
        for surface in self
            .surfaces
            .iter()
            .filter(|surface| surface.output == output)
        {
            if let Some(timer) = &surface.timer {
                timer.destroy();
            }
        }
        self.surfaces.retain(|surface| surface.output != output);
        if self.surfaces.is_empty() {
            self.exit = true;
        }
    }
}

impl LayerShellHandler for App {
    fn closed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &LayerSurface) {
        self.exit = true;
    }

    fn configure(
        &mut self,
        _: &Connection,
        qh: &QueueHandle<Self>,
        layer: &LayerSurface,
        configure: LayerSurfaceConfigure,
        _: u32,
    ) {
        let Some(surface) = self
            .surfaces
            .iter_mut()
            .find(|surface| surface.layer.wl_surface() == layer.wl_surface())
        else {
            return;
        };
        surface.width = NonZeroU32::new(configure.new_size.0)
            .map_or(surface.width.max(1), |value| value.get() as i32);
        surface.height = NonZeroU32::new(configure.new_size.1)
            .map_or(surface.height.max(1), |value| value.get() as i32);
        surface.drop_held();
        surface.configured = true;
        surface.dirty = true;
        surface.frame_ready = true;
        self.update_refresh();
        if let Err(error) = self.ensure_animation() {
            self.failure = Some(error);
            self.exit = true;
        } else {
            self.present_dirty(qh, true);
        }
    }
}

impl SeatHandler for App {
    fn seat_state(&mut self) -> &mut SeatState {
        &mut self.seat_state
    }
    fn new_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_seat::WlSeat) {}

    fn new_capability(
        &mut self,
        _: &Connection,
        qh: &QueueHandle<Self>,
        seat: wl_seat::WlSeat,
        capability: Capability,
    ) {
        if capability == Capability::Keyboard && self.keyboard.is_none() {
            match self.seat_state.get_keyboard(qh, &seat, None) {
                Ok(keyboard) => self.keyboard = Some(keyboard),
                Err(error) => self.failure = Some(anyhow!("creating keyboard: {error}")),
            }
        }
        if capability == Capability::Pointer && self.pointer.is_none() {
            match self.seat_state.get_pointer(qh, &seat) {
                Ok(pointer) => self.pointer = Some(pointer),
                Err(error) => self.failure = Some(anyhow!("creating pointer: {error}")),
            }
        }
    }

    fn remove_capability(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: wl_seat::WlSeat,
        capability: Capability,
    ) {
        if capability == Capability::Keyboard {
            self.keyboard.take();
        }
        if capability == Capability::Pointer {
            self.pointer.take();
        }
    }
    fn remove_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_seat::WlSeat) {}
}

impl KeyboardHandler for App {
    fn enter(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_keyboard::WlKeyboard,
        _: &wl_surface::WlSurface,
        _: u32,
        _: &[u32],
        _: &[Keysym],
    ) {
    }
    fn leave(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_keyboard::WlKeyboard,
        _: &wl_surface::WlSurface,
        _: u32,
    ) {
        // Hyprland transfers focus between per-output layer surfaces during startup.
        self.keyboard_transition(KeyboardTransition::FocusLeft);
    }
    fn press_key(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_keyboard::WlKeyboard,
        _: u32,
        _: KeyEvent,
    ) {
        self.keyboard_transition(KeyboardTransition::KeyPressed);
    }
    fn repeat_key(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_keyboard::WlKeyboard,
        _: u32,
        _: KeyEvent,
    ) {
    }
    fn release_key(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_keyboard::WlKeyboard,
        _: u32,
        _: KeyEvent,
    ) {
    }
    fn update_modifiers(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_keyboard::WlKeyboard,
        _: u32,
        _: Modifiers,
        _: RawModifiers,
        _: u32,
    ) {
    }
}

impl PointerHandler for App {
    fn pointer_frame(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_pointer::WlPointer,
        events: &[PointerEvent],
    ) {
        for event in events {
            if !self
                .surfaces
                .iter()
                .any(|surface| surface.matches(&event.surface))
            {
                continue;
            }
            match event.kind {
                PointerEventKind::Enter { .. } => self.last_pointer = Some(event.position),
                PointerEventKind::Motion { .. } => {
                    if self
                        .last_pointer
                        .is_some_and(|previous| previous != event.position)
                    {
                        self.request_dismiss();
                    }
                    self.last_pointer = Some(event.position);
                }
                PointerEventKind::Press { .. } => self.request_dismiss(),
                PointerEventKind::Axis {
                    horizontal,
                    vertical,
                    ..
                } if scrolled(&horizontal) || scrolled(&vertical) => self.request_dismiss(),
                PointerEventKind::Leave { .. } => self.last_pointer = None,
                PointerEventKind::Release { .. } | PointerEventKind::Axis { .. } => {}
            }
        }
    }
}

// A scroll's closing stop event carries no distance, so only a real scroll counts as input.
fn scrolled(axis: &AxisScroll) -> bool {
    axis.absolute != 0.0 || axis.discrete != 0 || axis.value120 != 0
}

impl ShmHandler for App {
    fn shm_state(&mut self) -> &mut Shm {
        &mut self.shm
    }
}

delegate_registry!(App);
impl ProvidesRegistryState for App {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry_state
    }
    registry_handlers![OutputState, SeatState];
}
smithay_client_toolkit::delegate_dispatch2!(App);

#[cfg(test)]
mod tests {
    use super::{AxisScroll, KeyboardTransition, scrolled};

    #[test]
    fn only_a_scroll_with_distance_is_user_activity() {
        let stop = AxisScroll {
            stop: true,
            ..AxisScroll::default()
        };
        assert!(!scrolled(&stop));
        assert!(scrolled(&AxisScroll {
            value120: 120,
            ..AxisScroll::default()
        }));
        assert!(scrolled(&AxisScroll {
            absolute: 4.5,
            ..AxisScroll::default()
        }));
    }

    #[test]
    fn output_focus_transfer_is_not_user_activity() {
        assert!(!KeyboardTransition::FocusLeft.dismisses());
        assert!(KeyboardTransition::KeyPressed.dismisses());
    }
}
