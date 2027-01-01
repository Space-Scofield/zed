//! PDF viewer item backed by the Jina engine (`zpdf` crate).

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::Result;
use gpui::{
    App, Context, Entity, EventEmitter, FocusHandle, Focusable, ImageSource, KeyDownEvent,
    RenderImage, ScrollEvent, ScrollHandle, SharedString, Task, Window, img, point, px,
};
use project::{Project, ProjectEntryId, ProjectPath};
use ui::{Tooltip, prelude::*};
use util::ResultExt as _;
use workspace::item::{Item, ItemBufferKind, ProjectItem};
use zpdf::viewer::ArenaRenderer;

const MIN_ZOOM: f32 = 0.25;
const MAX_ZOOM: f32 = 8.0;
const ZOOM_STEP: f32 = 1.25;
/// The renderer refuses pages above 64 MP; 8000 px on the long side stays under it.
const MAX_LADO_PX: f32 = 8000.0;
/// Room taken by the tab bar and our own toolbar when fitting a page to the window height.
const CHROME_HEIGHT: f32 = 110.0;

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

struct RenderedPage {
    page: u32,
    lado: u32,
    image: Arc<RenderImage>,
    width: u32,
    height: u32,
}

pub struct PdfView {
    item: Entity<PdfItem>,
    renderer: Option<ArenaRenderer>,
    page_count: u32,
    /// 1-based, as the engine counts pages.
    page: u32,
    /// 1.0 fits the page height to the window.
    zoom: f32,
    /// Width / height of each page seen so far, to size the next render right the first time.
    aspects: HashMap<u32, f32>,
    rendered: Option<RenderedPage>,
    error: Option<SharedString>,
    scroll_handle: ScrollHandle,
    focus_handle: FocusHandle,
}

impl PdfView {
    fn new(item: Entity<PdfItem>, cx: &mut Context<Self>) -> Self {
        let (renderer, page_count, error) = match ArenaRenderer::open(&item.read(cx).abs_path) {
            Ok((renderer, count)) => (Some(renderer), count, None),
            Err(err) => (
                None,
                0,
                Some(format!("Jina could not open this PDF: {err:?}").into()),
            ),
        };
        Self {
            item,
            renderer,
            page_count,
            page: 1,
            zoom: 1.0,
            aspects: HashMap::default(),
            rendered: None,
            error,
            scroll_handle: ScrollHandle::new(),
            focus_handle: cx.focus_handle(),
        }
    }

    fn go_to_page(&mut self, page: u32, cx: &mut Context<Self>) {
        let page = page.clamp(1, self.page_count.max(1));
        if page != self.page {
            self.page = page;
            self.scroll_handle.set_offset(point(px(0.), px(0.)));
            cx.notify();
        }
    }

    fn set_zoom(&mut self, zoom: f32, cx: &mut Context<Self>) {
        self.zoom = zoom.clamp(MIN_ZOOM, MAX_ZOOM);
        cx.notify();
    }

    /// Longest side, in device pixels, for the current page at the current zoom.
    fn target_lado(&self, window: &Window) -> u32 {
        let fit_height = (f32::from(window.viewport_size().height) - CHROME_HEIGHT).max(100.0)
            * window.scale_factor();
        let aspect = self.aspects.get(&self.page).copied().unwrap_or(1.0 / 1.414);
        (fit_height * self.zoom * aspect.max(1.0)).min(MAX_LADO_PX) as u32
    }

    /// Renders the current page if the cached image is for another page or size.
    // shortcut: renders on the UI thread (a few ms per page, tens for heavy ones); move to a background task if it stutters.
    fn ensure_rendered(&mut self, window: &mut Window) {
        let lado = self.target_lado(window);
        if self
            .rendered
            .as_ref()
            .is_some_and(|r| r.page == self.page && r.lado == lado)
        {
            return;
        }
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        match renderer.render_page_rgb24(self.page, lado) {
            Ok(out) => {
                let aspect = (out.w_pt / out.h_pt) as f32;
                let first_sight = self.aspects.insert(self.page, aspect).is_none();
                let image = rgb24_to_render_image(&out.rgb24, out.w_px, out.h_px);
                if let Some(previous) = self.rendered.replace(RenderedPage {
                    page: self.page,
                    lado,
                    image,
                    width: out.w_px,
                    height: out.h_px,
                }) {
                    window.drop_image(previous.image).log_err();
                }
                self.error = None;
                // A landscape page seen for the first time was rendered too small: size it again.
                if first_sight && aspect > 1.0 {
                    self.ensure_rendered(window);
                }
            }
            Err(err) => {
                self.error =
                    Some(format!("Jina could not render page {}: {err:?}", self.page).into());
            }
        }
    }

    fn handle_key_down(&mut self, event: &KeyDownEvent, _: &mut Window, cx: &mut Context<Self>) {
        let keystroke = &event.keystroke;
        if keystroke.modifiers.control || keystroke.modifiers.platform || keystroke.modifiers.alt {
            return;
        }
        match keystroke.key.as_str() {
            "pagedown" | "right" | "l" | "n" => self.go_to_page(self.page + 1, cx),
            "pageup" | "left" | "h" | "p" => self.go_to_page(self.page.saturating_sub(1), cx),
            "home" => self.go_to_page(1, cx),
            "end" => self.go_to_page(self.page_count, cx),
            "+" | "=" => self.set_zoom(self.zoom * ZOOM_STEP, cx),
            "-" => self.set_zoom(self.zoom / ZOOM_STEP, cx),
            "0" => self.set_zoom(1.0, cx),
            _ => return,
        }
        cx.stop_propagation();
    }

    fn handle_scroll_wheel(
        &mut self,
        event: &ScrollEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        // Ctrl + wheel zooms; a plain wheel scrolls the page (handled by the scroll container).
        if !(event.modifiers.control || event.modifiers.platform) {
            return;
        }
        let dy = f32::from(event.delta.pixel_delta(window.line_height()).y);
        if dy > 0.0 {
            self.set_zoom(self.zoom * ZOOM_STEP, cx);
        } else if dy < 0.0 {
            self.set_zoom(self.zoom / ZOOM_STEP, cx);
        }
        cx.stop_propagation();
    }

    fn render_toolbar(&self, cx: &mut Context<Self>) -> impl IntoElement {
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
                    .disabled(self.page <= 1)
                    .tooltip(Tooltip::text("Previous page (PageUp)"))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.go_to_page(this.page.saturating_sub(1), cx)
                    })),
            )
            .child(
                Label::new(format!("{} / {}", self.page, self.page_count)).size(LabelSize::Small),
            )
            .child(
                IconButton::new("pdf-next-page", IconName::ChevronRight)
                    .icon_size(IconSize::Small)
                    .disabled(self.page >= self.page_count)
                    .tooltip(Tooltip::text("Next page (PageDown)"))
                    .on_click(cx.listener(|this, _, _, cx| this.go_to_page(this.page + 1, cx))),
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
                    .tooltip(Tooltip::text("Fit page height (0)"))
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
        self.ensure_rendered(window);
        let scale = window.scale_factor();

        let page = match (&self.error, &self.rendered) {
            (Some(error), _) => div()
                .p_4()
                .child(Label::new(error.clone()).color(Color::Error))
                .into_any_element(),
            (None, Some(rendered)) => img(ImageSource::Render(rendered.image.clone()))
                .flex_none()
                .w(px(rendered.width as f32 / scale))
                .h(px(rendered.height as f32 / scale))
                .into_any_element(),
            (None, None) => div().into_any_element(),
        };

        v_flex()
            .track_focus(&self.focus_handle)
            .key_context("PdfViewer")
            .on_key_down(cx.listener(Self::handle_key_down))
            .size_full()
            .bg(cx.theme().colors().editor_background)
            .child(self.render_toolbar(cx))
            .child(
                div()
                    .id("pdf-scroll")
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .overflow_scroll()
                    .track_scroll(&self.scroll_handle)
                    .on_scroll(cx.listener(Self::handle_scroll_wheel))
                    .child(h_flex().min_w_full().justify_center().p_2().child(page)),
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
    fn converts_rgb_to_bgra() {
        let image = rgb24_to_render_image(&[1, 2, 3, 4, 5, 6], 2, 1);
        assert_eq!(image.as_bytes(0).unwrap(), &[3, 2, 1, 255, 6, 5, 4, 255]);
    }
}
