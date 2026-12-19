use std::{
    collections::HashMap,
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::{Context, Result, anyhow};
use fontdue::{Font, FontSettings, Metrics};

use crate::vt::Cell;

const FONT_PX: f32 = 24.0; // Qt's 18 pt terminal font at the standard 96 DPI.
const DEFAULT_FONT: &str = "JetBrainsMono Nerd Font";

struct Glyph {
    metrics: Metrics,
    coverage: Vec<u8>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Damage {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

pub struct Rasterizer {
    font: Font,
    glyphs: HashMap<(char, i32), Glyph>,
    cell_width: i32,
    cell_height: i32,
    ascent: i32,
}

impl Rasterizer {
    pub fn load() -> Result<Self> {
        let (path, index) = resolve_monospace_font(configured_font().as_deref())?;
        let data = fs::read(&path)
            .with_context(|| format!("cannot read monospace font {}", path.display()))?;
        let font = Font::from_bytes(
            data,
            FontSettings {
                collection_index: index,
                scale: FONT_PX,
                load_substitutions: false,
            },
        )
        .map_err(|error| anyhow!("cannot parse monospace font {}: {error}", path.display()))?;
        let line = font
            .horizontal_line_metrics(FONT_PX)
            .context("selected font has no horizontal metrics")?;
        let cell_width = font.metrics('M', FONT_PX).advance_width.round().max(1.0) as i32;
        let cell_height = line.new_line_size.ceil().max(1.0) as i32;
        let ascent = line.ascent.ceil() as i32;
        Ok(Self {
            font,
            glyphs: HashMap::new(),
            cell_width,
            cell_height,
            ascent,
        })
    }

    pub fn grid_size(&self, width: i32, height: i32, scale: i32) -> (i32, i32) {
        let scale = scale.max(1);
        (
            (width / (self.cell_width * scale)).max(1),
            (height / (self.cell_height * scale)).max(1),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        pixels: &mut [u8],
        width: i32,
        height: i32,
        cells: &[Cell],
        cols: i32,
        rows: i32,
        scale: i32,
    ) -> Result<()> {
        validate_target(pixels, width, height, cells, cols, rows)?;
        fill_rect(pixels, width, height, 0, 0, width, height, [0; 3], 255);
        self.draw_region(
            pixels, width, height, cells, cols, rows, 255, scale, 0, cols, 0, rows,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_delta(
        &mut self,
        pixels: &mut [u8],
        width: i32,
        height: i32,
        cells: &[Cell],
        previous: &[Cell],
        cols: i32,
        rows: i32,
        scale: i32,
    ) -> Result<Option<Damage>> {
        validate_target(pixels, width, height, cells, cols, rows)?;
        let count = cols.max(0) as usize * rows.max(0) as usize;
        if previous.len() < count {
            return Err(anyhow!("previous cell buffer is smaller than the frame"));
        }
        let (mut min_col, mut min_row) = (cols, rows);
        let (mut max_col, mut max_row) = (-1, -1);
        for row in 0..rows {
            for col in 0..cols {
                let index = row as usize * cols as usize + col as usize;
                if cells[index] != previous[index] {
                    min_col = min_col.min(col);
                    min_row = min_row.min(row);
                    max_col = max_col.max(col);
                    max_row = max_row.max(row);
                }
            }
        }
        if max_col < 0 {
            return Ok(None);
        }
        // Glyphs are clipped to their terminal cell, so the changed-cell
        // bounding box is sufficient and exactly reproducible.
        let col_start = min_col;
        let col_end = max_col + 1;
        let row_start = min_row;
        let row_end = max_row + 1;
        let scale = scale.max(1);
        let cell_width = self.cell_width * scale;
        let cell_height = self.cell_height * scale;
        let origin_x = (width - cols * cell_width) / 2;
        let origin_y = (height - rows * cell_height) / 2;
        let x0 = (origin_x + col_start * cell_width).clamp(0, width);
        let y0 = (origin_y + row_start * cell_height).clamp(0, height);
        let x1 = (origin_x + col_end * cell_width).clamp(0, width);
        let y1 = (origin_y + row_end * cell_height).clamp(0, height);
        if x1 <= x0 || y1 <= y0 {
            return Ok(None);
        }
        fill_rect(pixels, width, height, x0, y0, x1 - x0, y1 - y0, [0; 3], 255);
        self.draw_region(
            pixels, width, height, cells, cols, rows, 255, scale, col_start, col_end, row_start,
            row_end,
        );
        Ok(Some(Damage {
            x: x0,
            y: y0,
            width: x1 - x0,
            height: y1 - y0,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_region(
        &mut self,
        pixels: &mut [u8],
        width: i32,
        height: i32,
        cells: &[Cell],
        cols: i32,
        rows: i32,
        alpha: u8,
        scale: i32,
        col_start: i32,
        col_end: i32,
        row_start: i32,
        row_end: i32,
    ) {
        let scale = scale.max(1);
        let cell_width = self.cell_width * scale;
        let cell_height = self.cell_height * scale;
        let origin_x = (width - cols * cell_width) / 2;
        let origin_y = (height - rows * cell_height) / 2;
        for row in row_start..row_end {
            for col in col_start..col_end {
                let cell = cells[row as usize * cols as usize + col as usize];
                let x = origin_x + col * cell_width;
                let y = origin_y + row * cell_height;
                if cell.bg != [0; 3] {
                    fill_rect(
                        pixels,
                        width,
                        height,
                        x,
                        y,
                        cell_width,
                        cell_height,
                        cell.bg,
                        alpha,
                    );
                }
                if cell.ch == ' ' || cell.ch == '\0' {
                    continue;
                }
                if let Some(block) = block_element(cell.ch) {
                    draw_block(
                        pixels,
                        width,
                        height,
                        x,
                        y,
                        cell_width,
                        cell_height,
                        block,
                        cell.fg,
                        cell.bg,
                        alpha,
                    );
                    continue;
                }
                let key = (cell.ch, scale);
                let font = &self.font;
                let glyph = self.glyphs.entry(key).or_insert_with(|| {
                    let (metrics, coverage) = font.rasterize(cell.ch, FONT_PX * scale as f32);
                    Glyph { metrics, coverage }
                });
                let glyph_x = x + glyph.metrics.xmin;
                let baseline = y + self.ascent * scale;
                let glyph_y = baseline - glyph.metrics.ymin - glyph.metrics.height as i32;
                draw_glyph(
                    pixels,
                    width,
                    height,
                    glyph_x,
                    glyph_y,
                    x,
                    y,
                    cell_width,
                    cell_height,
                    glyph,
                    cell.fg,
                    cell.bg,
                    alpha,
                );
            }
        }
    }
}
/// `screensaver.font` in ~/.config/omarchy/shell.json: a font family or an absolute path. A
/// missing or malformed file, or a missing or empty key, means the default font.
fn configured_font() -> Option<String> {
    let home = env::var_os("HOME")?;
    let text = fs::read_to_string(PathBuf::from(home).join(".config/omarchy/shell.json")).ok()?;
    font_setting_from_shell_json(&text)
}

fn font_setting_from_shell_json(text: &str) -> Option<String> {
    serde_json::from_str::<serde_json::Value>(text)
        .ok()?
        .pointer("/screensaver/font")?
        .as_str()
        .map(str::trim)
        .filter(|font| !font.is_empty())
        .map(str::to_owned)
}

/// The configured font, else JetBrains Mono Nerd Font, else the closest monospace font
/// `fc-match` finds, with the face index to load from it.
fn resolve_monospace_font(setting: Option<&str>) -> Result<(PathBuf, u32)> {
    if let Some(setting) = setting {
        if let Some(font) = configured_font_file(setting) {
            return Ok(font);
        }
        eprintln!("screensaver.font {setting:?} not found; using the default font");
    }
    if let Some(font) = font_family_file(DEFAULT_FONT) {
        return Ok(font);
    }
    let output = Command::new("fc-match")
        .args([
            "-f",
            "%{file}\n",
            "JetBrainsMono Nerd Font,JetBrains Mono,monospace:style=Regular",
        ])
        .output()
        .context("cannot locate a monospace font: fc-match failed")?;
    let path = PathBuf::from(
        String::from_utf8(output.stdout)
            .context("fc-match returned a non-UTF-8 font path")?
            .lines()
            .next()
            .unwrap_or_default(),
    );
    if !output.status.success() || !path.is_file() {
        return Err(anyhow!("fc-match did not return a readable monospace font"));
    }
    Ok((path, 0))
}

fn configured_font_file(setting: &str) -> Option<(PathBuf, u32)> {
    let path = Path::new(setting);
    if path.is_absolute() {
        return path.is_file().then(|| (path.to_path_buf(), 0));
    }
    font_family_file(setting)
}

/// The regular face of exactly this family. Names go to `fc-list`, not `fc-match`: fc-match
/// always answers, and `omarchy font set` binds the user's monospace font strongly enough that
/// it answers with that font whatever family is asked for. The face is picked by weight, slant
/// and width rather than `style=Regular`, which Nerd Fonts also give their Thin to ExtraBold
/// faces, and which DejaVu calls Book.
fn font_family_file(family: &str) -> Option<(PathBuf, u32)> {
    let output = Command::new("fc-list")
        .args([
            "-f",
            "%{file}\t%{index}\n",
            &format!(
                "{}:weight=regular:slant=roman:width=normal",
                escape_fc_name(family)
            ),
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    first_font_file(&String::from_utf8_lossy(&output.stdout))
}

/// A family name inside a fontconfig pattern, where `-`, `:` and `,` separate fields.
fn escape_fc_name(family: &str) -> String {
    let mut escaped = String::with_capacity(family.len());
    for ch in family.chars() {
        if matches!(ch, '\\' | '-' | ':' | ',') {
            escaped.push('\\');
        }
        escaped.push(ch);
    }
    escaped
}

/// The first readable font in fc-list's `file<TAB>index` lines, in sorted order so the choice
/// doesn't depend on fontconfig's cache order.
fn first_font_file(listing: &str) -> Option<(PathBuf, u32)> {
    let mut fonts: Vec<(PathBuf, u32)> = listing
        .lines()
        .filter_map(|line| {
            let (file, index) = line.split_once('\t')?;
            // fontconfig keeps a variable font's named instance in the high 16 bits.
            Some((
                PathBuf::from(file),
                index.trim().parse::<u32>().ok()? & 0xFFFF,
            ))
        })
        .filter(|(file, _)| file.is_file())
        .collect();
    fonts.sort();
    fonts.into_iter().next()
}

fn validate_target(
    pixels: &[u8],
    width: i32,
    height: i32,
    cells: &[Cell],
    cols: i32,
    rows: i32,
) -> Result<()> {
    let pixel_count = width.max(0) as usize * height.max(0) as usize * 4;
    let cell_count = cols.max(0) as usize * rows.max(0) as usize;
    if pixels.len() < pixel_count || cells.len() < cell_count {
        return Err(anyhow!("raster target is smaller than the frame"));
    }
    Ok(())
}

/// A block element, drawn as exact fractions of the cell the way terminals draw them: the font's
/// glyphs stop short of the line gap and leave a seam between rows.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Block {
    /// Rectangles as (left, top, right, bottom) in eighths of the cell.
    Rects(&'static [[i32; 4]]),
    /// The whole cell, with this many quarters of the foreground over the background.
    Shade(u16),
}

fn block_element(ch: char) -> Option<Block> {
    const UL: [i32; 4] = [0, 0, 4, 4];
    const UR: [i32; 4] = [4, 0, 8, 4];
    const LL: [i32; 4] = [0, 4, 4, 8];
    const LR: [i32; 4] = [4, 4, 8, 8];
    let rects: &'static [[i32; 4]] = match ch {
        '▀' => &[[0, 0, 8, 4]],
        '▁' => &[[0, 7, 8, 8]],
        '▂' => &[[0, 6, 8, 8]],
        '▃' => &[[0, 5, 8, 8]],
        '▄' => &[[0, 4, 8, 8]],
        '▅' => &[[0, 3, 8, 8]],
        '▆' => &[[0, 2, 8, 8]],
        '▇' => &[[0, 1, 8, 8]],
        '█' => &[[0, 0, 8, 8]],
        '▉' => &[[0, 0, 7, 8]],
        '▊' => &[[0, 0, 6, 8]],
        '▋' => &[[0, 0, 5, 8]],
        '▌' => &[[0, 0, 4, 8]],
        '▍' => &[[0, 0, 3, 8]],
        '▎' => &[[0, 0, 2, 8]],
        '▏' => &[[0, 0, 1, 8]],
        '▐' => &[[4, 0, 8, 8]],
        '░' => return Some(Block::Shade(1)),
        '▒' => return Some(Block::Shade(2)),
        '▓' => return Some(Block::Shade(3)),
        '▔' => &[[0, 0, 8, 1]],
        '▕' => &[[7, 0, 8, 8]],
        '▖' => &[LL],
        '▗' => &[LR],
        '▘' => &[UL],
        '▙' => &[UL, LL, LR],
        '▚' => &[UL, LR],
        '▛' => &[UL, UR, LL],
        '▜' => &[UL, UR, LR],
        '▝' => &[UR],
        '▞' => &[UR, LL],
        '▟' => &[UR, LL, LR],
        _ => return None,
    };
    Some(Block::Rects(rects))
}

#[allow(clippy::too_many_arguments)]
fn draw_block(
    pixels: &mut [u8],
    width: i32,
    height: i32,
    x: i32,
    y: i32,
    cell_width: i32,
    cell_height: i32,
    block: Block,
    fg: [u8; 3],
    bg: [u8; 3],
    alpha: u8,
) {
    match block {
        Block::Rects(rects) => {
            for [left, top, right, bottom] in rects {
                // Edges snap to the same pixels in neighbouring cells, so blocks meet without a seam.
                let x0 = x + cell_width * left / 8;
                let y0 = y + cell_height * top / 8;
                let x1 = x + cell_width * right / 8;
                let y1 = y + cell_height * bottom / 8;
                fill_rect(pixels, width, height, x0, y0, x1 - x0, y1 - y0, fg, alpha);
            }
        }
        Block::Shade(quarters) => {
            let mix = |f: u8, b: u8| {
                ((u16::from(f) * quarters + u16::from(b) * (4 - quarters)) / 4) as u8
            };
            let rgb = [mix(fg[0], bg[0]), mix(fg[1], bg[1]), mix(fg[2], bg[2])];
            fill_rect(
                pixels,
                width,
                height,
                x,
                y,
                cell_width,
                cell_height,
                rgb,
                alpha,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_rect(
    pixels: &mut [u8],
    width: i32,
    height: i32,
    x: i32,
    y: i32,
    rect_width: i32,
    rect_height: i32,
    rgb: [u8; 3],
    alpha: u8,
) {
    let x0 = x.clamp(0, width);
    let y0 = y.clamp(0, height);
    let x1 = (x + rect_width).clamp(0, width);
    let y1 = (y + rect_height).clamp(0, height);
    let premultiplied = [
        multiply(rgb[2], alpha),
        multiply(rgb[1], alpha),
        multiply(rgb[0], alpha),
        alpha,
    ];
    let fill = |bytes: &mut [u8]| {
        // Vec and wl_shm storage are word-aligned; keep a byte fallback for the
        // generic slice contract.
        let (prefix, words, suffix) = unsafe { bytes.align_to_mut::<u32>() };
        if prefix.is_empty() && suffix.is_empty() {
            words.fill(u32::from_ne_bytes(premultiplied));
        } else {
            let (pixels, remainder) = bytes.as_chunks_mut::<4>();
            debug_assert!(remainder.is_empty());
            pixels.fill(premultiplied);
        }
    };
    if x0 == 0 && y0 == 0 && x1 == width && y1 == height {
        fill(&mut pixels[..width as usize * height as usize * 4]);
        return;
    }
    for row in y0..y1 {
        let start = (row as usize * width as usize + x0 as usize) * 4;
        let end = (row as usize * width as usize + x1 as usize) * 4;
        fill(&mut pixels[start..end]);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_glyph(
    pixels: &mut [u8],
    width: i32,
    height: i32,
    x: i32,
    y: i32,
    clip_x: i32,
    clip_y: i32,
    clip_width: i32,
    clip_height: i32,
    glyph: &Glyph,
    foreground: [u8; 3],
    background: [u8; 3],
    alpha: u8,
) {
    for glyph_y in 0..glyph.metrics.height as i32 {
        let target_y = y + glyph_y;
        if !(0..height).contains(&target_y) || !(clip_y..clip_y + clip_height).contains(&target_y) {
            continue;
        }
        for glyph_x in 0..glyph.metrics.width as i32 {
            let target_x = x + glyph_x;
            if !(0..width).contains(&target_x) || !(clip_x..clip_x + clip_width).contains(&target_x)
            {
                continue;
            }
            let coverage =
                glyph.coverage[glyph_y as usize * glyph.metrics.width + glyph_x as usize];
            if coverage == 0 {
                continue;
            }
            let mix = |foreground: u8, background: u8| {
                let value = u16::from(foreground) * u16::from(coverage)
                    + u16::from(background) * u16::from(255 - coverage);
                (value / 255) as u8
            };
            let rgb = [
                mix(foreground[0], background[0]),
                mix(foreground[1], background[1]),
                mix(foreground[2], background[2]),
            ];
            let offset = (target_y as usize * width as usize + target_x as usize) * 4;
            pixels[offset..offset + 4].copy_from_slice(&[
                multiply(rgb[2], alpha),
                multiply(rgb[1], alpha),
                multiply(rgb[0], alpha),
                alpha,
            ]);
        }
    }
}

fn multiply(color: u8, alpha: u8) -> u8 {
    (u16::from(color) * u16::from(alpha) / 255) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stacked_full_blocks_leave_no_seam() {
        let Ok(mut rasterizer) = Rasterizer::load() else {
            eprintln!("no monospace font; skipping");
            return;
        };
        let fg = [200, 100, 50];
        let cell = Cell {
            ch: '█',
            fg,
            bg: [0; 3],
        };
        let (width, height) = (rasterizer.cell_width, rasterizer.cell_height * 2);
        let mut pixels = vec![0u8; (width * height * 4) as usize];
        rasterizer
            .render(&mut pixels, width, height, &[cell, cell], 1, 2, 1)
            .unwrap();
        let expected = [fg[2], fg[1], fg[0], 255];
        for (index, pixel) in pixels.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(
                *pixel, expected,
                "pixel {index} of a 1x2 block column is not foreground"
            );
        }
    }

    #[test]
    fn reads_the_font_from_shell_json() {
        let setting = |text| font_setting_from_shell_json(text);
        assert_eq!(
            setting(r#"{"idle": {"screensaver": 150}, "screensaver": {"font": "Iosevka"}}"#)
                .as_deref(),
            Some("Iosevka")
        );
        assert_eq!(
            setting(r#"{"screensaver": {"font": " /usr/share/fonts/a.ttf "}}"#).as_deref(),
            Some("/usr/share/fonts/a.ttf")
        );
    }

    #[test]
    fn no_font_without_a_usable_setting() {
        for text in [
            r#"{"idle": {"screensaver": 150}}"#,
            r#"{"screensaver": {"effects": ["print"]}}"#,
            r#"{"screensaver": {"font": ""}}"#,
            r#"{"screensaver": {"font": "   "}}"#,
            r#"{"screensaver": {"font": 12}}"#,
            r#"{"screensaver": {"font": null}}"#,
            r#"{"screensaver": "Iosevka"}"#,
            "{not json",
        ] {
            assert_eq!(font_setting_from_shell_json(text), None, "{text}");
        }
    }

    #[test]
    fn a_configured_path_is_used_as_is() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        let setting = path.to_str().unwrap();
        assert_eq!(configured_font_file(setting), Some((path.clone(), 0)));
        assert_eq!(resolve_monospace_font(Some(setting)).unwrap(), (path, 0));
    }

    #[test]
    fn a_missing_configured_path_is_not_used() {
        assert_eq!(configured_font_file("/no/such/font.ttf"), None);
    }

    #[test]
    fn picks_the_first_readable_font_fc_list_names() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let listing = format!(
            "{readme}\t0\n/a/missing/font.ttf\t0\nnot a listing\n{cargo}\t262144\n",
            readme = dir.join("README.md").display(),
            cargo = dir.join("Cargo.toml").display(),
        );
        assert_eq!(first_font_file(&listing), Some((dir.join("Cargo.toml"), 0)));
        assert_eq!(first_font_file(""), None);
    }

    #[test]
    fn escapes_fontconfig_separators_in_family_names() {
        assert_eq!(escape_fc_name("Noto Sans Mono"), "Noto Sans Mono");
        assert_eq!(escape_fc_name(r"a-b:c,d\e"), r"a\-b\:c\,d\\e");
    }

    #[test]
    fn a_lower_half_meets_the_upper_half_below_it() {
        let Ok(mut rasterizer) = Rasterizer::load() else {
            eprintln!("no monospace font; skipping");
            return;
        };
        let fg = [200, 100, 50];
        let lower = Cell {
            ch: '▄',
            fg,
            bg: [0; 3],
        };
        let upper = Cell {
            ch: '▀',
            fg,
            bg: [0; 3],
        };
        let (width, cell_height) = (rasterizer.cell_width, rasterizer.cell_height);
        let height = cell_height * 2;
        let mut pixels = vec![0u8; (width * height * 4) as usize];
        rasterizer
            .render(&mut pixels, width, height, &[lower, upper], 1, 2, 1)
            .unwrap();
        let (band_top, band_bottom) = (cell_height * 4 / 8, cell_height + cell_height * 4 / 8);
        for (index, pixel) in pixels.as_chunks::<4>().0.iter().enumerate() {
            let row = index as i32 / width;
            let expected = if (band_top..band_bottom).contains(&row) {
                [fg[2], fg[1], fg[0], 255]
            } else {
                [0, 0, 0, 255]
            };
            assert_eq!(
                *pixel, expected,
                "row {row} of a lower half over an upper half"
            );
        }
    }
}
