//! PDF viewer item backed by the Jina engine (`zpdf` crate).

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use anyhow::Result;
use gpui::{
    AnyElement, App, Context, DispatchPhase, Entity, EventEmitter, FocusHandle, Focusable,
    ImageSource, KeyDownEvent, ListAlignment, ListOffset, ListScrollEvent, ListState, PinchEvent,
    Point, RenderImage, ScrollDelta, ScrollEvent, ScrollHandle, SharedString, Task, Window, canvas,
    img, list, point, px,
};
use project::{Project, ProjectEntryId, ProjectPath};
use settings::{RegisterSetting, Settings};
use ui::{Tooltip, prelude::*};
use util::ResultExt as _;
use workspace::item::{Item, ItemBufferKind, ProjectItem};
use zpdf::viewer::ArenaRenderer;

const MIN_ZOOM: f32 = 0.25;
const MAX_ZOOM: f32 = 8.0;
const ZOOM_STEP: f32 = 1.25;
/// The renderer refuses pages above 64 MP; 8000 px on the long side stays under it.
const MAX_LADO_PX: f32 = 8000.0;
/// Margin around pages, in logical pixels.
const PAGE_MARGIN: f32 = 16.0;
/// Rendered pages kept around the visible one; farther ones are dropped from the GPU atlas.
const CACHE_RADIUS: usize = 6;
const LINE_SCROLL: f32 = 60.0;
const DEFAULT_ASPECT: f32 = 1.0 / 1.414;
/// While zooming, pages are stretched; they render sharp once the size holds still this long.
const SETTLE_DELAY: Duration = Duration::from_millis(150);

/// The settings for the PDF viewer.
#[derive(Clone, Debug, Default, RegisterSetting)]
pub struct PdfViewerSettings {
    /// Multiplier for wheel and touchpad scroll speed over PDF pages.
    pub scroll_sensitivity: f32,
}

impl Settings for PdfViewerSettings {
    fn from_settings(content: &settings::SettingsContent) -> Self {
        Self {
            scroll_sensitivity: content
                .pdf_viewer
                .clone()
                .unwrap()
                .scroll_sensitivity
                .unwrap(),
        }
    }
}

pub fn init(cx: &mut App) {
    workspace::register_project_item::<PdfView>(cx);
}

/// A `.pdf` file in a local project. The engine opens the file itself, via `mmap`.
pub struct PdfItem {
    abs_path: PathBuf,
    project_path: ProjectPath,
    entry_id: Option<ProjectEntryId>,
}

fn is_pdf(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("pdf"))
}

impl project::ProjectItem for PdfItem {
    fn try_open(
        project: &Entity<Project>,
        path: &ProjectPath,
        cx: &mut App,
    ) -> Option<Task<Result<Entity<Self>>>> {
        let project = project.read(cx);
        // shortcut: local projects only (the engine needs a real file to mmap); remote ones fall back to the editor.
        if !project.is_local() {
            return None;
        }
        let abs_path = project.absolute_path(path, cx)?;
        if !is_pdf(&abs_path) {
            return None;
        }
        let entry_id = project.entry_for_path(path, cx).map(|entry| entry.id);
        let project_path = path.clone();
        Some(Task::ready(Ok(cx.new(|_| PdfItem {
            abs_path,
            project_path,
            entry_id,
        }))))
    }

    fn entry_id(&self, _: &App) -> Option<ProjectEntryId> {
        self.entry_id
    }

    fn project_path(&self, _: &App) -> Option<ProjectPath> {
        Some(self.project_path.clone())
    }

    fn is_dirty(&self) -> bool {
        false
    }
}

enum CachedPage {
    Image(Arc<RenderImage>),
    Error(SharedString),
}

pub struct PdfView {
    item: Entity<PdfItem>,
    renderer: Option<ArenaRenderer>,
    open_error: Option<SharedString>,
    page_count: usize,
    /// 1.0 fits the page width to the pane.
    zoom: f32,
    /// Page width in device pixels that `cache` was rendered for.
    cache_width_px: u32,
    /// Page width in device pixels that the list was last laid out for.
    layout_width_px: u32,
    /// Fires once the width stops changing, to render pages at the new size.
    settle_task: Option<Task<()>>,
    settled: bool,
    /// Rendered pages by 0-based index.
    cache: HashMap<usize, CachedPage>,
    /// Width / height of each page seen so far; unseen pages borrow page 1's.
    aspects: HashMap<usize, f32>,
    list_state: ListState,
    /// Tracks the pane's bounds, to fit pages to its width, and scrolls horizontally when zoomed in.
    hscroll: ScrollHandle,
    /// Lines per mouse-wheel notch, from the desktop settings.
    wheel_lines: f32,
    focus_handle: FocusHandle,
}

/// gpui turns one wheel notch into this many lines, whatever the desktop says.
const GPUI_WHEEL_LINES: f32 = 3.0;

/// KDE's "lines per wheel notch" (`WheelScrollLines` in `kdeglobals`); 3 elsewhere.
fn desktop_wheel_lines() -> f32 {
    let config = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")));
    config
        .and_then(|dir| std::fs::read_to_string(dir.join("kdeglobals")).ok())
        .and_then(|text| parse_wheel_lines(&text))
        .unwrap_or(GPUI_WHEEL_LINES)
}

fn parse_wheel_lines(kdeglobals: &str) -> Option<f32> {
    kdeglobals
        .lines()
        .find_map(|line| line.trim().strip_prefix("WheelScrollLines="))
        .and_then(|value| value.trim().parse::<f32>().ok())
        .filter(|lines| *lines > 0.0)
}

/// Scroll distance as the desktop would apply it, undoing gpui's own scaling.
fn desktop_scroll_delta(delta: ScrollDelta, wheel_lines: f32, line_height: f32) -> Point<f32> {
    match delta {
        // shortcut: gpui's Linux backends triple touchpad deltas; divide back so the system speed applies as in other apps. Drop this if gpui stops doing it.
        ScrollDelta::Pixels(p) if cfg!(target_os = "linux") => {
            point(f32::from(p.x) / 3.0, f32::from(p.y) / 3.0)
        }
        ScrollDelta::Pixels(p) => point(f32::from(p.x), f32::from(p.y)),
        ScrollDelta::Lines(l) => {
            let scale = wheel_lines / GPUI_WHEEL_LINES * line_height;
            point(l.x * scale, l.y * scale)
        }
    }
}

impl PdfView {
    fn new(item: Entity<PdfItem>, cx: &mut Context<Self>) -> Self {
        let (renderer, page_count, open_error) = match ArenaRenderer::open(&item.read(cx).abs_path)
        {
            Ok((renderer, count)) => (Some(renderer), count as usize, None),
            Err(err) => (
                None,
                0,
                Some(format!("Jina could not open this PDF: {err:?}").into()),
            ),
        };
        let list_state = ListState::new(page_count, ListAlignment::Top, px(1000.));
        // Keep the page counter in the toolbar current while scrolling.
        list_state.set_scroll_handler(cx.listener(|_, _: &ListScrollEvent, _, cx| cx.notify()));
        Self {
            item,
            renderer,
            open_error,
            page_count,
            zoom: 1.0,
            cache_width_px: 0,
            layout_width_px: 0,
            settle_task: None,
            settled: false,
            cache: HashMap::default(),
            aspects: HashMap::default(),
            list_state,
            hscroll: ScrollHandle::new(),
            wheel_lines: desktop_wheel_lines(),
            focus_handle: cx.focus_handle(),
        }
    }

    /// 0-based index of the page at the top of the viewport.
    fn current_page(&self) -> usize {
        self.list_state.logical_scroll_top().item_ix
    }

    fn go_to_page(&mut self, ix: usize, cx: &mut Context<Self>) {
        self.list_state.scroll_to(ListOffset {
            item_ix: ix.min(self.page_count.saturating_sub(1)),
            offset_in_item: px(0.),
        });
        cx.notify();
    }

    fn set_zoom(&mut self, zoom: f32, cx: &mut Context<Self>) {
        self.zoom = zoom.clamp(MIN_ZOOM, MAX_ZOOM);
        cx.notify();
    }

    /// Page width in logical pixels at the current zoom.
    fn page_width(&self, window: &Window) -> f32 {
        let pane_width = f32::from(self.hscroll.bounds().size.width);
        // Before the first layout the pane's width is unknown; guess from the window.
        let pane_width = if pane_width > 0.0 {
            pane_width
        } else {
            f32::from(window.viewport_size().width) * 0.6
        };
        (pane_width - 2.0 * PAGE_MARGIN).max(100.0) * self.zoom
    }

    fn aspect(&self, ix: usize) -> f32 {
        self.aspects
            .get(&ix)
            .or_else(|| self.aspects.get(&0))
            .copied()
            .unwrap_or(DEFAULT_ASPECT)
    }

    /// Drops cached pages rendered at another size, or too far from the viewport.
    fn trim_cache(&mut self, width_px: u32, window: &mut Window) {
        let current = self.current_page();
        let resized = width_px != self.cache_width_px;
        self.cache_width_px = width_px;
        let mut dropped = Vec::new();
        self.cache.retain(|&ix, page| {
            let keep = !resized && ix.abs_diff(current) <= CACHE_RADIUS;
            if !keep && let CachedPage::Image(image) = page {
                dropped.push(image.clone());
            }
            keep
        });
        for image in dropped {
            window.drop_image(image).log_err();
        }
    }

    // shortcut: renders on the UI thread (a few ms per page, tens for heavy ones); move to a background task if it stutters.
    fn render_page(&mut self, ix: usize, width_px: u32) {
        if self.cache.contains_key(&ix) {
            return;
        }
        let guess = self.aspect(ix);
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        // The engine sizes by the long side; for portrait pages that is the height.
        let lado = |aspect: f32| (width_px as f32 / aspect.min(1.0)).min(MAX_LADO_PX) as u32;
        let page = (ix + 1) as u32;
        let mut result = renderer.render_page_rgb24(page, lado(guess));
        if let Ok(out) = &result {
            let real = (out.w_pt / out.h_pt) as f32;
            self.aspects.insert(ix, real);
            // First sight of a page shaped unlike the guess: render again at the right size.
            if (real.min(1.0) - guess.min(1.0)).abs() > 0.01 {
                result = renderer.render_page_rgb24(page, lado(real));
            }
        }
        let cached = match result {
            Ok(out) => CachedPage::Image(rgb24_to_render_image(&out.rgb24, out.w_px, out.h_px)),
            Err(err) => {
                CachedPage::Error(format!("Jina could not render page {page}: {err:?}").into())
            }
        };
        self.cache.insert(ix, cached);
    }

    fn render_entry(
        &mut self,
        ix: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let width = self.page_width(window);
        self.render_page(ix, self.cache_width_px);
        let height = width / self.aspect(ix);
        let page = match self.cache.get(&ix) {
            Some(CachedPage::Image(image)) => img(ImageSource::Render(image.clone()))
                .w(px(width))
                .h(px(height))
                .into_any_element(),
            Some(CachedPage::Error(error)) => div()
                .w(px(width))
                .p_4()
                .child(Label::new(error.clone()).color(Color::Error))
                .into_any_element(),
            None => div().w(px(width)).h(px(height)).into_any_element(),
        };
        div()
            .w_full()
            .flex()
            .justify_center()
            .pb(px(PAGE_MARGIN))
            .bg(cx.theme().colors().editor_background)
            .child(page)
            .into_any_element()
    }

    fn handle_key_down(&mut self, event: &KeyDownEvent, _: &mut Window, cx: &mut Context<Self>) {
        let keystroke = &event.keystroke;
        if keystroke.modifiers.control || keystroke.modifiers.platform || keystroke.modifiers.alt {
            return;
        }
        let current = self.current_page();
        match keystroke.key.as_str() {
            "pagedown" | "right" | "n" => self.go_to_page(current + 1, cx),
            "pageup" | "left" | "p" => self.go_to_page(current.saturating_sub(1), cx),
            "home" => self.go_to_page(0, cx),
            "end" => self.go_to_page(self.page_count, cx),
            "down" | "j" => self.list_state.scroll_by(px(LINE_SCROLL)),
            "up" | "k" => self.list_state.scroll_by(px(-LINE_SCROLL)),
            "+" | "=" => self.set_zoom(self.zoom * ZOOM_STEP, cx),
            "-" => self.set_zoom(self.zoom / ZOOM_STEP, cx),
            "0" => self.set_zoom(1.0, cx),
            _ => return,
        }
        cx.notify();
        cx.stop_propagation();
    }

    /// Handles every wheel and touchpad scroll over the pages, before the list sees it.
    fn handle_scroll(&mut self, event: &ScrollEvent, window: &mut Window, cx: &mut Context<Self>) {
        let line_height = f32::from(window.line_height());
        let delta = desktop_scroll_delta(event.delta, self.wheel_lines, line_height);
        if event.modifiers.control || event.modifiers.platform {
            if delta.y > 0.0 {
                self.set_zoom(self.zoom * ZOOM_STEP, cx);
            } else if delta.y < 0.0 {
                self.set_zoom(self.zoom / ZOOM_STEP, cx);
            }
            return;
        }
        // A floor keeps a mistyped 0 from freezing the view.
        let delta = delta
            * PdfViewerSettings::get_global(cx)
                .scroll_sensitivity
                .max(0.01);
        self.list_state.scroll_by(px(-delta.y));
        if delta.x != 0.0 {
            let offset = self.hscroll.offset();
            let max = self.hscroll.max_offset();
            let x = (f32::from(offset.x) + delta.x).clamp(-f32::from(max.x), 0.0);
            self.hscroll.set_offset(point(px(x), offset.y));
        }
        cx.notify();
    }

    fn handle_pinch(&mut self, event: &PinchEvent, _: &mut Window, cx: &mut Context<Self>) {
        self.set_zoom(self.zoom * (1.0 + event.delta), cx);
    }

    /// Takes scroll events over the pages in the capture phase, so the list never applies gpui's scaling.
    fn scroll_interceptor(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let view = cx.entity().downgrade();
        canvas(
            |_, _, _| {},
            move |bounds, _, window, _| {
                window.on_mouse_event(move |event: &ScrollEvent, phase, window, cx| {
                    if phase != DispatchPhase::Capture || !bounds.contains(&event.position) {
                        return;
                    }
                    if let Some(view) = view.upgrade() {
                        view.update(cx, |this, cx| this.handle_scroll(event, window, cx));
                        cx.stop_propagation();
                    }
                });
            },
        )
        .absolute()
        .inset_0()
    }

    fn render_toolbar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let current = self.current_page();
        h_flex()
            .flex_none()
            .w_full()
            .justify_center()
            .gap_1()
            .p_1()
            .border_b_1()
            .border_color(cx.theme().colors().border)
            .bg(cx.theme().colors().toolbar_background)
            .child(
                IconButton::new("pdf-prev-page", IconName::ChevronLeft)
                    .icon_size(IconSize::Small)
                    .disabled(current == 0)
                    .tooltip(Tooltip::text("Previous page (PageUp)"))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.go_to_page(current.saturating_sub(1), cx)
                    })),
            )
            .child(
                Label::new(format!(
                    "{} / {}",
                    (current + 1).min(self.page_count),
                    self.page_count
                ))
                .size(LabelSize::Small),
            )
            .child(
                IconButton::new("pdf-next-page", IconName::ChevronRight)
                    .icon_size(IconSize::Small)
                    .disabled(current + 1 >= self.page_count)
                    .tooltip(Tooltip::text("Next page (PageDown)"))
                    .on_click(cx.listener(move |this, _, _, cx| this.go_to_page(current + 1, cx))),
            )
            .child(div().w_4())
            .child(
                IconButton::new("pdf-zoom-out", IconName::Dash)
                    .icon_size(IconSize::Small)
                    .disabled(self.zoom <= MIN_ZOOM)
                    .tooltip(Tooltip::text("Zoom out (-)"))
                    .on_click(
                        cx.listener(|this, _, _, cx| this.set_zoom(this.zoom / ZOOM_STEP, cx)),
                    ),
            )
            .child(
                Button::new("pdf-zoom-reset", format!("{:.0}%", self.zoom * 100.0))
                    .label_size(LabelSize::Small)
                    .tooltip(Tooltip::text("Fit page width (0)"))
                    .on_click(cx.listener(|this, _, _, cx| this.set_zoom(1.0, cx))),
            )
            .child(
                IconButton::new("pdf-zoom-in", IconName::Plus)
                    .icon_size(IconSize::Small)
                    .disabled(self.zoom >= MAX_ZOOM)
                    .tooltip(Tooltip::text("Zoom in (+)"))
                    .on_click(
                        cx.listener(|this, _, _, cx| this.set_zoom(this.zoom * ZOOM_STEP, cx)),
                    ),
            )
    }
}

/// Jina outputs packed RGB; GPUI wants BGRA.
fn rgb24_to_render_image(rgb: &[u8], width: u32, height: u32) -> Arc<RenderImage> {
    let mut bgra = Vec::with_capacity(rgb.len() / 3 * 4);
    for px in rgb.chunks_exact(3) {
        bgra.extend_from_slice(&[px[2], px[1], px[0], 0xff]);
    }
    let buffer = image::RgbaImage::from_raw(width, height, bgra)
        .expect("Jina returned width * height * 3 bytes");
    Arc::new(RenderImage::new(vec![image::Frame::new(buffer)]))
}

impl Render for PdfView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let width = self.page_width(window);
        let width_px = (width * window.scale_factor()) as u32;
        let resized = width_px != self.layout_width_px;
        if resized {
            self.layout_width_px = width_px;
            self.list_state.remeasure();
        }
        if self.cache_width_px == 0 || self.settled {
            self.settled = false;
            self.trim_cache(width_px, window);
        } else {
            // Replacing the task restarts the delay: render sharp only when the size holds still.
            if resized && width_px != self.cache_width_px {
                self.settle_task = Some(cx.spawn(async move |this, cx| {
                    cx.background_executor().timer(SETTLE_DELAY).await;
                    this.update(cx, |this, cx| {
                        this.settle_task = None;
                        this.settled = true;
                        cx.notify();
                    })
                    .ok();
                }));
            }
            self.trim_cache(self.cache_width_px, window);
        }

        let body = if let Some(error) = &self.open_error {
            div()
                .p_4()
                .child(Label::new(error.clone()).color(Color::Error))
                .into_any_element()
        } else {
            div()
                .id("pdf-hscroll")
                .size_full()
                .overflow_x_scroll()
                .track_scroll(&self.hscroll)
                .child(
                    list(self.list_state.clone(), cx.processor(Self::render_entry))
                        .h_full()
                        .min_w_full()
                        .w(px(width + 2.0 * PAGE_MARGIN))
                        .pt(px(PAGE_MARGIN)),
                )
                .into_any_element()
        };

        v_flex()
            .track_focus(&self.focus_handle)
            .key_context("PdfViewer")
            .on_key_down(cx.listener(Self::handle_key_down))
            .on_pinch(cx.listener(Self::handle_pinch))
            .size_full()
            .bg(cx.theme().colors().editor_background)
            .child(self.render_toolbar(cx))
            .child(
                div()
                    .relative()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .child(body)
                    .child(self.scroll_interceptor(cx)),
            )
    }
}

impl EventEmitter<()> for PdfView {}

impl Focusable for PdfView {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl Item for PdfView {
    type Event = ();

    fn tab_content_text(&self, _: usize, cx: &App) -> SharedString {
        self.item
            .read(cx)
            .abs_path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned().into())
            .unwrap_or_else(|| "PDF".into())
    }

    fn tab_tooltip_text(&self, cx: &App) -> Option<SharedString> {
        Some(
            self.item
                .read(cx)
                .abs_path
                .to_string_lossy()
                .into_owned()
                .into(),
        )
    }

    fn for_each_project_item(
        &self,
        cx: &App,
        f: &mut dyn FnMut(gpui::EntityId, &dyn project::ProjectItem),
    ) {
        f(self.item.entity_id(), self.item.read(cx))
    }

    fn buffer_kind(&self, _: &App) -> ItemBufferKind {
        ItemBufferKind::Singleton
    }
}

impl ProjectItem for PdfView {
    type Item = PdfItem;

    fn for_project_item(
        _: Entity<Project>,
        _: Option<&workspace::Pane>,
        item: Entity<Self::Item>,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        Self::new(item, cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_pdf_extension_case_insensitively() {
        assert!(is_pdf(Path::new("/a/b.pdf")));
        assert!(is_pdf(Path::new("/a/B.PDF")));
        assert!(!is_pdf(Path::new("/a/b.png")));
        assert!(!is_pdf(Path::new("/a/pdf")));
    }

    #[test]
    fn reads_kde_wheel_lines() {
        assert_eq!(parse_wheel_lines("[KDE]\nWheelScrollLines=8\n"), Some(8.0));
        assert_eq!(parse_wheel_lines("[KDE]\nfoo=1\n"), None);
        assert_eq!(parse_wheel_lines("WheelScrollLines=0\n"), None);
    }

    #[test]
    fn scales_scroll_like_the_desktop() {
        // A wheel notch arrives as 3 lines; with 8 desktop lines of 20 px it scrolls 160 px.
        let wheel = desktop_scroll_delta(ScrollDelta::Lines(point(0.0, 3.0)), 8.0, 20.0);
        assert_eq!(wheel, point(0.0, 160.0));
        let touch = desktop_scroll_delta(ScrollDelta::Pixels(point(px(0.), px(30.))), 8.0, 20.0);
        let expected = if cfg!(target_os = "linux") {
            10.0
        } else {
            30.0
        };
        assert_eq!(touch, point(0.0, expected));
    }

    #[test]
    fn converts_rgb_to_bgra() {
        let image = rgb24_to_render_image(&[1, 2, 3, 4, 5, 6], 2, 1);
        assert_eq!(image.as_bytes(0).unwrap(), &[3, 2, 1, 255, 6, 5, 4, 255]);
    }
}
