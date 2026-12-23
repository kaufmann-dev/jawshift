//! Flat widgets and vector icons in `trislice`'s style, plus narrow-sidebar numeric inputs.

use egui::{
    Align, Align2, Color32, CornerRadius, DragValue, FontId, Frame, Layout, Margin, Painter, Pos2,
    Rect, Response, RichText, Role, Sense, Shape, Stroke, StrokeKind, TextureHandle, Ui, Vec2,
    WidgetInfo, pos2, vec2,
};

use crate::theme;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Icon {
    FolderOpen,
    Import,
    Save,
    SaveAs,
    Undo,
    Redo,
    Profile,
    Maximize,
    Restore,
    Check,
    Close,
    AlertCircle,
    WarningTriangle,
    Cube3d,
}

/// Paints a crisp vector icon inside `rect`.
pub fn paint_icon(painter: &Painter, rect: Rect, icon: Icon, color: Color32) {
    let s = rect.width().min(rect.height());
    let o = rect.center() - vec2(s * 0.5, s * 0.5);
    let p = |x: f32, y: f32| pos2(o.x + x * s, o.y + y * s);
    let stroke = Stroke::new((s * 0.095).clamp(1.25, 2.0), color);

    match icon {
        Icon::Cube3d => {
            let [top, bottom, center] = [p(0.50, 0.12), p(0.50, 0.88), p(0.50, 0.50)];
            let [top_left, top_right] = [p(0.16, 0.31), p(0.84, 0.31)];
            let [bottom_left, bottom_right] = [p(0.16, 0.69), p(0.84, 0.69)];
            painter.add(Shape::closed_line(
                vec![top, top_right, bottom_right, bottom, bottom_left, top_left],
                stroke,
            ));
            painter.line_segment([top_left, center], stroke);
            painter.line_segment([top_right, center], stroke);
            painter.line_segment([center, bottom], stroke);
        }
        Icon::FolderOpen => {
            painter.add(Shape::closed_line(
                vec![
                    p(0.12, 0.24),
                    p(0.40, 0.24),
                    p(0.50, 0.34),
                    p(0.88, 0.34),
                    p(0.88, 0.80),
                    p(0.12, 0.80),
                ],
                stroke,
            ));
        }
        Icon::Import => {
            painter.line_segment([p(0.50, 0.12), p(0.50, 0.60)], stroke);
            painter.add(Shape::line(
                vec![p(0.30, 0.42), p(0.50, 0.62), p(0.70, 0.42)],
                stroke,
            ));
            painter.add(Shape::line(
                vec![p(0.14, 0.62), p(0.14, 0.86), p(0.86, 0.86), p(0.86, 0.62)],
                stroke,
            ));
        }
        Icon::Save | Icon::SaveAs => {
            painter.add(Shape::closed_line(
                vec![
                    p(0.14, 0.14),
                    p(0.68, 0.14),
                    p(0.86, 0.32),
                    p(0.86, 0.86),
                    p(0.14, 0.86),
                ],
                stroke,
            ));
            painter.line_segment([p(0.34, 0.32), p(0.58, 0.32)], stroke);
            if icon == Icon::Save {
                painter.add(Shape::line(
                    vec![p(0.32, 0.86), p(0.32, 0.58), p(0.68, 0.58), p(0.68, 0.86)],
                    stroke,
                ));
            } else {
                painter.line_segment([p(0.50, 0.46), p(0.50, 0.74)], stroke);
                painter.line_segment([p(0.36, 0.60), p(0.64, 0.60)], stroke);
            }
        }
        Icon::Undo | Icon::Redo => {
            let flip = |point: Pos2| {
                if icon == Icon::Redo {
                    pos2(2.0 * rect.center().x - point.x, point.y)
                } else {
                    point
                }
            };
            let mut path = vec![p(0.20, 0.42), p(0.58, 0.42)];
            path.extend((0..=10).map(|i| {
                let angle = -std::f32::consts::FRAC_PI_2 + std::f32::consts::PI * (i as f32 / 10.0);
                p(0.58, 0.60) + vec2(angle.cos(), angle.sin()) * s * 0.18
            }));
            path.push(p(0.36, 0.78));
            painter.add(Shape::line(path.into_iter().map(flip).collect(), stroke));
            painter.add(Shape::line(
                vec![
                    flip(p(0.36, 0.26)),
                    flip(p(0.20, 0.42)),
                    flip(p(0.36, 0.58)),
                ],
                stroke,
            ));
        }
        Icon::Profile => {
            // A head in right profile: anterior to screen-right, as in the view it selects.
            painter.add(Shape::closed_line(
                vec![
                    p(0.30, 0.88),
                    p(0.30, 0.68),
                    p(0.18, 0.50),
                    p(0.20, 0.28),
                    p(0.38, 0.13),
                    p(0.60, 0.14),
                    p(0.74, 0.28),
                    p(0.74, 0.42),
                    p(0.85, 0.56),
                    p(0.75, 0.60),
                    p(0.74, 0.74),
                    p(0.58, 0.76),
                    p(0.58, 0.88),
                ],
                stroke,
            ));
        }
        Icon::Maximize => {
            painter.line_segment([p(0.56, 0.18), p(0.82, 0.18)], stroke);
            painter.line_segment([p(0.82, 0.18), p(0.82, 0.44)], stroke);
            painter.line_segment([p(0.56, 0.44), p(0.82, 0.18)], stroke);
            painter.line_segment([p(0.44, 0.82), p(0.18, 0.82)], stroke);
            painter.line_segment([p(0.18, 0.82), p(0.18, 0.56)], stroke);
            painter.line_segment([p(0.44, 0.56), p(0.18, 0.82)], stroke);
        }
        Icon::Restore => {
            painter.line_segment([p(0.56, 0.44), p(0.82, 0.18)], stroke);
            painter.line_segment([p(0.56, 0.22), p(0.56, 0.44)], stroke);
            painter.line_segment([p(0.56, 0.44), p(0.78, 0.44)], stroke);
            painter.line_segment([p(0.44, 0.56), p(0.18, 0.82)], stroke);
            painter.line_segment([p(0.22, 0.56), p(0.44, 0.56)], stroke);
            painter.line_segment([p(0.44, 0.56), p(0.44, 0.78)], stroke);
        }
        Icon::Check => {
            painter.add(Shape::line(
                vec![p(0.18, 0.52), p(0.42, 0.74), p(0.84, 0.26)],
                stroke,
            ));
        }
        Icon::Close => {
            painter.line_segment([p(0.24, 0.24), p(0.76, 0.76)], stroke);
            painter.line_segment([p(0.76, 0.24), p(0.24, 0.76)], stroke);
        }
        Icon::AlertCircle => {
            painter.circle_stroke(rect.center(), s * 0.39, stroke);
            painter.line_segment([p(0.50, 0.28), p(0.50, 0.56)], stroke);
            painter.circle_filled(p(0.50, 0.70), (s * 0.065).max(1.0), color);
        }
        Icon::WarningTriangle => {
            painter.add(Shape::closed_line(
                vec![p(0.50, 0.14), p(0.88, 0.82), p(0.12, 0.82)],
                stroke,
            ));
            painter.line_segment([p(0.50, 0.38), p(0.50, 0.60)], stroke);
            painter.circle_filled(p(0.50, 0.71), (s * 0.06).max(1.0), color);
        }
    }
}

/// Loads the logo without its tile as a texture that stays smooth at toolbar size.
pub fn load_logo(ctx: &egui::Context) -> TextureHandle {
    let icon = eframe::icon_data::from_png_bytes(include_bytes!("../assets/emblem.png"))
        .expect("the bundled emblem is a valid PNG");
    ctx.load_texture(
        "logo",
        egui::ColorImage::from_rgba_unmultiplied(
            [icon.width as usize, icon.height as usize],
            &icon.rgba,
        ),
        egui::TextureOptions::LINEAR.with_mipmap_mode(Some(egui::TextureFilter::Linear)),
    )
}

/// The logo in a `slot`, `size` points wide.
pub fn brand_mark(ui: &mut Ui, logo: &TextureHandle, slot: Vec2, size: f32) {
    let (rect, _) = ui.allocate_exact_size(slot, Sense::hover());
    ui.painter().image(
        logo.id(),
        Rect::from_center_size(rect.center(), Vec2::splat(size)),
        Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
        Color32::WHITE,
    );
}

/// How a button looks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Secondary,
    Primary,
    Danger,
}

fn kind_colors(kind: Kind, hovered: bool) -> (Color32, Color32, Color32) {
    match (kind, hovered) {
        (Kind::Secondary, false) => (theme::CONTROL, theme::BORDER_SUBTLE, theme::TEXT),
        (Kind::Secondary, true) => (theme::HOVERED, theme::BORDER, theme::TEXT),
        (Kind::Primary, false) => (theme::SELECTED, theme::BORDER_STRONG, theme::TEXT),
        (Kind::Primary, true) => (theme::SELECTED, theme::TEXT_SECONDARY, theme::TEXT),
        (Kind::Danger, false) => (theme::ERROR_BG, theme::ERROR_BORDER, theme::ERROR),
        (Kind::Danger, true) => (theme::ERROR_BORDER, theme::ERROR, theme::TEXT),
    }
}

fn focus_ring(ui: &Ui, response: &Response, radius: f32) {
    if response.has_focus() {
        ui.painter().rect_stroke(
            response.rect,
            radius,
            Stroke::new(2.0, theme::FOCUS),
            StrokeKind::Inside,
        );
    }
}

/// Square flat icon button (28 × 28) with hover, disabled and focus states.
pub fn icon_button(ui: &mut Ui, icon: Icon, label: &str, enabled: bool, tooltip: &str) -> Response {
    ui.add_enabled_ui(enabled, |ui| {
        let (rect, response) = ui.allocate_exact_size(Vec2::splat(28.0), Sense::click());
        response.widget_info(|| WidgetInfo::labeled(Role::Button, ui.is_enabled(), label));
        let (fill, border, fg) = if response.hovered() {
            (theme::HOVERED, theme::BORDER, theme::TEXT)
        } else {
            (Color32::TRANSPARENT, Color32::TRANSPARENT, theme::MUTED)
        };
        ui.painter().rect(
            rect,
            theme::RADIUS,
            fill,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
        focus_ring(ui, &response, theme::RADIUS);
        paint_icon(
            ui.painter(),
            Rect::from_center_size(rect.center(), Vec2::splat(15.0)),
            icon,
            fg,
        );
        response.on_hover_text(tooltip)
    })
    .inner
}

/// A text button with an optional leading icon.
#[derive(Clone, Copy, Debug)]
pub struct Button<'a> {
    label: &'a str,
    kind: Kind,
    icon: Option<Icon>,
    shortcut: Option<&'a str>,
    enabled: bool,
}

impl<'a> Button<'a> {
    pub fn new(label: &'a str, kind: Kind) -> Self {
        Self {
            label,
            kind,
            icon: None,
            shortcut: None,
            enabled: true,
        }
    }

    pub fn icon(mut self, icon: Icon) -> Self {
        self.icon = Some(icon);
        self
    }

    /// Shows a keyboard shortcut as a keycap at the end.
    pub fn shortcut(mut self, shortcut: &'a str) -> Self {
        self.shortcut = Some(shortcut);
        self
    }

    pub fn enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    fn width(&self, ui: &Ui) -> f32 {
        let label = ui
            .painter()
            .layout_no_wrap(self.label.into(), FontId::proportional(12.5), theme::TEXT)
            .size()
            .x;
        let icon = if self.icon.is_some() { 18.0 } else { 0.0 };
        (label + icon + self.keycap_width(ui) + 18.0).ceil()
    }

    /// The width of the keycap and the gap before it.
    fn keycap_width(&self, ui: &Ui) -> f32 {
        self.shortcut.map_or(0.0, |text| {
            ui.painter()
                .layout_no_wrap(text.into(), FontId::monospace(10.5), theme::MUTED)
                .size()
                .x
                + 18.0
        })
    }

    pub fn show(self, ui: &mut Ui) -> Response {
        let width = self.width(ui);
        self.show_sized(ui, width)
    }

    /// Shows the button `width` points wide with its content centred; long labels are cut.
    pub fn show_sized(self, ui: &mut Ui, width: f32) -> Response {
        ui.add_enabled_ui(self.enabled, |ui| {
            let (rect, response) = ui.allocate_exact_size(vec2(width, 28.0), Sense::click());
            response.widget_info(|| WidgetInfo::labeled(Role::Button, ui.is_enabled(), self.label));
            let (fill, border, fg) = kind_colors(self.kind, response.hovered());
            let painter = ui.painter();
            painter.rect(
                rect,
                theme::RADIUS,
                fill,
                Stroke::new(1.0, border),
                StrokeKind::Inside,
            );
            focus_ring(ui, &response, theme::RADIUS);
            let icon_w = if self.icon.is_some() { 18.0 } else { 0.0 };
            let key_w = self.keycap_width(ui);
            let mut job = egui::text::LayoutJob::simple_singleline(
                self.label.into(),
                FontId::proportional(12.5),
                fg,
            );
            job.wrap = egui::text::TextWrapping::truncate_at_width(
                (width - icon_w - key_w - 12.0).max(8.0),
            );
            let galley = painter.layout_job(job);
            let mut x = rect.center().x - (icon_w + galley.size().x + key_w) * 0.5;
            if let Some(icon) = self.icon {
                paint_icon(
                    painter,
                    Rect::from_center_size(pos2(x + 7.0, rect.center().y), Vec2::splat(14.0)),
                    icon,
                    fg,
                );
                x += icon_w;
            }
            painter.galley(pos2(x, rect.center().y - galley.size().y * 0.5), galley, fg);
            if let Some(text) = self.shortcut {
                let key =
                    painter.layout_no_wrap(text.into(), FontId::monospace(10.5), theme::MUTED);
                let key_width = key.size().x + 10.0;
                let key_rect = Rect::from_center_size(
                    pos2(rect.right() - 7.0 - key_width * 0.5, rect.center().y),
                    vec2(key_width, 18.0),
                );
                painter.rect(
                    key_rect,
                    theme::RADIUS_SM,
                    theme::WELL,
                    Stroke::new(1.0, theme::BORDER),
                    StrokeKind::Inside,
                );
                painter.galley(key_rect.center() - key.size() * 0.5, key, theme::MUTED);
            }
            response
        })
        .inner
    }
}

/// A button that shrinks to its icon when `compact`, keeping its accessible name.
pub fn collapsing_button(
    ui: &mut Ui,
    icon: Icon,
    label: &str,
    enabled: bool,
    compact: bool,
    tooltip: &str,
) -> Response {
    if compact {
        icon_button(ui, icon, label, enabled, tooltip)
    } else {
        Button::new(label, Kind::Secondary)
            .icon(icon)
            .enabled(enabled)
            .show(ui)
            .on_hover_text(tooltip)
    }
}

/// Full-width secondary button that never overflows narrow sidebars.
pub fn full_button(ui: &mut Ui, text: &str, enabled: bool) -> Response {
    full_button_of(ui, text, Kind::Secondary, enabled)
}

/// Full-width button for a stage's main action.
pub fn primary_button(ui: &mut Ui, text: &str, enabled: bool) -> Response {
    full_button_of(ui, text, Kind::Primary, enabled)
}

pub fn full_button_of(ui: &mut Ui, text: &str, kind: Kind, enabled: bool) -> Response {
    let width = ui.available_width();
    Button::new(text, kind)
        .enabled(enabled)
        .show_sized(ui, width)
}

/// Equal-width buttons that fill the row. Returns the index of the clicked one.
pub fn equal_buttons(ui: &mut Ui, buttons: &[(&str, Kind)]) -> Option<usize> {
    let gap = 6.0;
    let count = buttons.len().max(1) as f32;
    let width = ((ui.available_width() - gap * (count - 1.0)) / count).floor();
    let mut clicked = None;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        for (index, &(label, kind)) in buttons.iter().enumerate() {
            if Button::new(label, kind).show_sized(ui, width).clicked() {
                clicked = Some(index);
            }
        }
    });
    clicked
}

/// Recessed selector for mutually exclusive options `(value, label, enabled)`, sharing the
/// available width equally. Returns the newly chosen option.
pub fn segmented_toggle<T: PartialEq + Copy>(
    ui: &mut Ui,
    value: T,
    choices: &[(T, &str, bool)],
) -> Option<T> {
    let mut chosen = None;
    Frame::new()
        .fill(theme::WELL)
        .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
        .corner_radius(theme::RADIUS)
        .inner_margin(1.0)
        .show(ui, |ui| {
            let gap = 2.0;
            let count = choices.len().max(1) as f32;
            let width = ((ui.available_width() - gap * (count - 1.0)) / count).max(24.0);
            // Rows are at least as tall as a control, which would pad the segments.
            ui.spacing_mut().interact_size.y = 24.0;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for &(choice, label, enabled) in choices {
                    let selected = value == choice;
                    ui.add_enabled_ui(enabled, |ui| {
                        let (rect, response) =
                            ui.allocate_exact_size(vec2(width, 24.0), Sense::click());
                        response.widget_info(|| {
                            WidgetInfo::selected(Role::Button, ui.is_enabled(), selected, label)
                        });
                        let (fill, border, fg) = if selected {
                            (theme::SELECTED, theme::BORDER_STRONG, theme::TEXT)
                        } else if response.hovered() {
                            (theme::HOVERED, Color32::TRANSPARENT, theme::TEXT)
                        } else {
                            (
                                Color32::TRANSPARENT,
                                Color32::TRANSPARENT,
                                theme::TEXT_SECONDARY,
                            )
                        };
                        ui.painter().rect(
                            rect,
                            theme::RADIUS_SM,
                            fill,
                            Stroke::new(1.0, border),
                            StrokeKind::Inside,
                        );
                        focus_ring(ui, &response, theme::RADIUS_SM);
                        ui.painter().text(
                            rect.center(),
                            Align2::CENTER_CENTER,
                            label,
                            FontId::proportional(11.5),
                            fg,
                        );
                        if response.clicked() && !selected {
                            chosen = Some(choice);
                        }
                    });
                }
            });
        });
    chosen
}

/// What stands before the name in a [`viewport_header_chip`].
#[derive(Clone, Copy, Debug)]
pub enum HeaderLead {
    Bar(Color32),
    Icon(Icon),
}

/// Title chip in the top-left corner of a pane. Returns its rect.
pub fn viewport_header_chip(
    painter: &Painter,
    pane: Rect,
    name: &str,
    detail: &str,
    lead: HeaderLead,
) -> Rect {
    let (name_color, lead_width) = match lead {
        HeaderLead::Bar(color) => (color, 9.0),
        HeaderLead::Icon(_) => (theme::TEXT, 17.0),
    };
    let name = painter.layout_no_wrap(name.into(), FontId::proportional(12.5), name_color);
    let has_detail = !detail.is_empty();
    let detail = painter.layout_no_wrap(
        detail.into(),
        FontId::monospace(11.5),
        theme::TEXT_SECONDARY,
    );
    let short = (lead_width + name.size().x + 14.0).ceil();
    let long = (short + 10.0 + detail.size().x).ceil();
    let left_top = pane.min + vec2(8.0, 8.0);
    let width = if has_detail { long } else { short };
    let chip = Rect::from_min_size(left_top, vec2(width, 24.0));
    painter.rect(
        chip,
        theme::RADIUS_SM,
        theme::OVERLAY_BG,
        Stroke::new(1.0, theme::OVERLAY_BORDER),
        StrokeKind::Inside,
    );
    let x = chip.left() + 7.0;
    let middle = chip.center().y;
    match lead {
        HeaderLead::Bar(color) => {
            let bar = Rect::from_center_size(pos2(x + 1.5, middle), vec2(3.0, 12.0));
            painter.rect_filled(bar, 1.5, color);
        }
        HeaderLead::Icon(icon) => {
            let glyph = Rect::from_center_size(pos2(x + 6.0, middle), vec2(12.0, 12.0));
            paint_icon(painter, glyph, icon, theme::TEXT_SECONDARY);
        }
    }
    let name_at = pos2(x + lead_width, middle - name.size().y * 0.5);
    painter.galley(name_at, name, name_color);
    if has_detail {
        let x = chip.right() - 7.0 - detail.size().x;
        painter.vline(
            x - 5.0,
            (chip.top() + 6.0)..=(chip.bottom() - 6.0),
            Stroke::new(1.0, theme::BORDER),
        );
        let detail_at = pos2(x, middle - detail.size().y * 0.5);
        painter.galley(detail_at, detail, theme::TEXT_SECONDARY);
    }
    chip
}

/// Quiet text on a translucent chip in the bottom-left corner of a pane; it is cut to fit.
pub fn viewport_hint(painter: &Painter, pane: Rect, text: &str) {
    let mut job = egui::text::LayoutJob::simple_singleline(
        text.into(),
        FontId::proportional(12.0),
        theme::TEXT_SECONDARY,
    );
    job.wrap = egui::text::TextWrapping::truncate_at_width((pane.width() - 28.0).max(20.0));
    let galley = painter.layout_job(job);
    let size = galley.size() + vec2(12.0, 6.0);
    let rect = Rect::from_min_size(pos2(pane.left() + 8.0, pane.bottom() - size.y - 8.0), size);
    painter.rect(
        rect,
        theme::RADIUS_SM,
        theme::OVERLAY_BG,
        Stroke::new(1.0, theme::OVERLAY_BORDER),
        StrokeKind::Inside,
    );
    painter.galley(rect.min + vec2(6.0, 3.0), galley, theme::TEXT_SECONDARY);
}

/// A one-pixel separator line across the available width.
pub fn hairline(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 1.0), Sense::hover());
    ui.painter().hline(
        rect.x_range(),
        rect.center().y,
        Stroke::new(1.0, theme::BORDER_SUBTLE),
    );
}

/// A short vertical separator between groups of toolbar buttons.
pub fn separator(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(vec2(8.0, 20.0), Sense::hover());
    ui.painter().vline(
        rect.center().x,
        rect.y_range(),
        Stroke::new(1.0, theme::BORDER),
    );
}

/// Quiet uppercase caption above a card.
pub fn section_label(ui: &mut Ui, title: &str) {
    ui.label(
        RichText::new(title.to_uppercase())
            .size(10.5)
            .color(theme::MUTED),
    );
}

/// Quiet label above or beside a single control.
pub fn field_label(ui: &mut Ui, text: &str) -> Response {
    ui.label(RichText::new(text).size(11.5).color(theme::TEXT_SECONDARY))
}

/// Heading and one-paragraph introduction of a workflow stage.
pub fn stage_heading(ui: &mut Ui, title: &str, text: &str) {
    ui.label(RichText::new(title).size(15.5).color(theme::TEXT));
    if !text.is_empty() {
        note(ui, text);
    }
}

/// Uppercase caption with a flat raised card below it.
pub fn section_card(ui: &mut Ui, title: &str, add_contents: impl FnOnce(&mut Ui)) {
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 4.0;
        section_label(ui, title);
        Frame::new()
            .fill(theme::RAISED)
            .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
            .corner_radius(CornerRadius::same(theme::RADIUS as u8))
            .inner_margin(Margin::same(8))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
                add_contents(ui);
            });
    });
}

/// A checkbox whose empty box stands out from the card behind it.
pub fn checkbox(ui: &mut Ui, checked: &mut bool, label: &str) -> Response {
    ui.scope(|ui| {
        let widgets = &mut ui.visuals_mut().widgets;
        widgets.inactive.bg_fill = theme::WELL;
        widgets.inactive.bg_stroke = Stroke::new(1.0, theme::BORDER_STRONG);
        widgets.hovered.bg_stroke = Stroke::new(1.0, theme::BORDER_STRONG);
        for state in [
            &mut widgets.inactive,
            &mut widgets.hovered,
            &mut widgets.active,
        ] {
            state.corner_radius = egui::CornerRadius::same(3);
        }
        ui.checkbox(checked, label)
    })
    .inner
}

/// A recessed numeric field with monospace digits.
pub fn numeric_field(ui: &mut Ui, size: Vec2, value: DragValue<'_>) -> Response {
    ui.scope(|ui| {
        ui.style_mut().override_font_id = Some(FontId::monospace(11.5));
        ui.spacing_mut().button_padding.x = 6.0;
        let widgets = &mut ui.visuals_mut().widgets;
        for (state, border) in [
            (&mut widgets.inactive, theme::BORDER_SUBTLE),
            (&mut widgets.hovered, theme::BORDER),
            (&mut widgets.active, theme::BORDER_STRONG),
        ] {
            state.bg_fill = theme::WELL;
            state.weak_bg_fill = theme::WELL;
            state.bg_stroke = Stroke::new(1.0, border);
            state.corner_radius = CornerRadius::same(theme::RADIUS_SM as u8);
        }
        ui.add_sized(size, value)
    })
    .inner
}

/// Restores the value of a numeric field that was left without typing, which would otherwise round
/// it to the shown decimals.
pub fn keep_unedited(response: &Response, before: f64, value: &mut f64, decimals: usize) {
    if response.lost_focus() && format!("{before:.decimals$}") == format!("{value:.decimals$}") {
        *value = before;
    }
}

/// Three-axis horizontal numeric input (`R`, `A`, `S` or custom axis labels) sized to fit a 350 px sidebar.
///
/// Returns `(changed_now, committed)` where `committed` is true on focus loss or Enter/drag stop.
#[allow(clippy::too_many_arguments)]
pub fn vec3_inputs(
    ui: &mut Ui,
    id_salt: &str,
    label: &str,
    axes: [&str; 3],
    values: &mut [f64; 3],
    min: f64,
    max: f64,
    speed: f64,
    decimals: usize,
    enabled: bool,
) -> (bool, bool) {
    let mut changed = false;
    let mut committed = false;
    ui.push_id(id_salt, |ui| {
        if !label.is_empty() {
            field_label(ui, label);
        }
        let avail = ui.available_width();
        let gap = 6.0;
        let cell_w = ((avail - gap * 2.0) / 3.0).max(52.0);
        ui.add_enabled_ui(enabled, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for i in 0..3 {
                    let before = values[i];
                    let resp = numeric_field(
                        ui,
                        Vec2::new(cell_w, 26.0),
                        DragValue::new(&mut values[i])
                            .range(min..=max)
                            .speed(speed)
                            .fixed_decimals(decimals)
                            .prefix(format!("{} ", axes[i])),
                    );
                    keep_unedited(&resp, before, &mut values[i], decimals);
                    if resp.changed() {
                        changed = true;
                    }
                    if resp.drag_stopped()
                        || (resp.lost_focus()
                            && !ui.input(|inp| inp.key_pressed(egui::Key::Escape)))
                    {
                        committed = true;
                    }
                }
            });
        });
    });
    (changed, committed)
}

/// Muted wrappable note label.
pub fn note(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).size(11.5).color(theme::MUTED));
}

/// Severity of a status pill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    Success,
    Warning,
}

/// Status pill with a leading icon; long text is cut and shown in full as a tooltip.
pub fn status_pill(ui: &mut Ui, severity: Severity, text: &str) -> Response {
    let (fg, bg, border, icon) = match severity {
        Severity::Success => (
            theme::SUCCESS,
            theme::SUCCESS_BG,
            theme::SUCCESS_BORDER,
            Icon::Check,
        ),
        Severity::Warning => (
            theme::WARNING,
            theme::WARNING_BG,
            theme::WARNING_BORDER,
            Icon::WarningTriangle,
        ),
    };
    let max_width = ui.available_width().clamp(80.0, 420.0);
    let mut job =
        egui::text::LayoutJob::simple_singleline(text.into(), FontId::proportional(11.5), fg);
    job.wrap = egui::text::TextWrapping::truncate_at_width((max_width - 26.0).max(40.0));
    let galley = ui.painter().layout_job(job);
    let width = (galley.size().x + 26.0).min(max_width);
    let (rect, response) = ui.allocate_exact_size(vec2(width, 20.0), Sense::hover());
    response.widget_info(|| WidgetInfo::labeled(Role::Label, true, text));
    let painter = ui.painter();
    painter.rect(
        rect,
        theme::RADIUS_SM,
        bg,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    paint_icon(
        painter,
        Rect::from_center_size(pos2(rect.left() + 10.0, rect.center().y), Vec2::splat(11.0)),
        icon,
        fg,
    );
    painter.galley(
        pos2(rect.left() + 19.0, rect.center().y - galley.size().y * 0.5),
        galley,
        fg,
    );
    response.on_hover_text(text)
}

/// Thin flat progress bar.
pub fn progress_bar(ui: &mut Ui, width: f32, fraction: f32) {
    let (rect, response) = ui.allocate_exact_size(vec2(width, 6.0), Sense::hover());
    let fraction = fraction.clamp(0.0, 1.0);
    response.widget_info(|| {
        let mut info = WidgetInfo::new(Role::ProgressIndicator);
        info.value = Some(f64::from(fraction));
        info
    });
    ui.painter().rect_filled(rect, 3.0, theme::CONTROL);
    let fill = Rect::from_min_size(rect.min, vec2(rect.width() * fraction, rect.height()));
    ui.painter().rect_filled(fill, 3.0, theme::TEXT);
}

/// The raised card of empty and loading screens.
pub fn card_frame() -> Frame {
    Frame::new()
        .fill(theme::RAISED)
        .stroke(Stroke::new(1.0, theme::BORDER))
        .corner_radius(theme::RADIUS)
        .inner_margin(Margin::symmetric(28, 24))
}

/// Dims the window and says what a drop will do while files hover over it.
pub fn drop_overlay(ctx: &egui::Context, text: &str) {
    if ctx.input(|input| input.raw.hovered_files.is_empty()) {
        return;
    }
    let layer = egui::LayerId::new(egui::Order::Foreground, egui::Id::unique("drop_overlay"));
    let painter = ctx.layer_painter(layer);
    let screen = ctx.content_rect();
    painter.rect_filled(
        screen,
        0.0,
        Color32::from_rgba_unmultiplied(13, 15, 19, 214),
    );
    let card = Align2::CENTER_CENTER.align_size_within_rect(vec2(320.0, 148.0), screen);
    painter.rect(
        card,
        theme::RADIUS,
        theme::RAISED,
        Stroke::new(2.0, theme::BORDER_STRONG),
        StrokeKind::Inside,
    );
    paint_icon(
        &painter,
        Rect::from_center_size(card.center() - vec2(0.0, 22.0), Vec2::splat(32.0)),
        Icon::FolderOpen,
        theme::TEXT,
    );
    painter.text(
        card.center() + vec2(0.0, 20.0),
        Align2::CENTER_CENTER,
        text,
        FontId::proportional(16.0),
        theme::TEXT,
    );
}

/// What happened in a modal dialog.
pub struct ModalResponse {
    /// The footer button that was clicked.
    pub clicked: Option<usize>,
    /// The dialog was dismissed: close button, Esc or, where allowed, a click on the backdrop.
    pub dismissed: bool,
}

/// Shows a modal dialog: a dimmed backdrop, a title with a close button, a hairline, the body and
/// `buttons` at the bottom right. Dialogs that hold typed text set `keep_on_backdrop_click`, so a
/// stray click does not discard it.
pub fn modal(
    ctx: &egui::Context,
    title: &str,
    width: f32,
    keep_on_backdrop_click: bool,
    buttons: &[(&str, Kind)],
    body: impl FnOnce(&mut Ui),
) -> ModalResponse {
    let mut close = false;
    let mut clicked = None;
    let modal = egui::Modal::new(egui::Id::unique(("modal", title)))
        .backdrop_color(Color32::from_black_alpha(156))
        .frame(
            Frame::new()
                .fill(theme::RAISED)
                .stroke(Stroke::new(1.0, theme::BORDER))
                .corner_radius(theme::RADIUS)
                .inner_margin(18.0),
        )
        .show(ctx, |ui| {
            ui.set_width(width.min(ctx.content_rect().width() - 40.0));
            ui.horizontal(|ui| {
                ui.label(RichText::new(title).size(15.5).color(theme::TEXT));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if icon_button(ui, Icon::Close, "Close", true, "Close (Esc)").clicked() {
                        close = true;
                    }
                });
            });
            ui.add_space(10.0);
            hairline(ui);
            ui.add_space(12.0);
            body(ui);
            ui.add_space(theme::SPACING_LG);
            ui.horizontal(|ui| {
                let gap = theme::SPACING;
                let total: f32 = buttons
                    .iter()
                    .map(|&(label, kind)| Button::new(label, kind).width(ui) + gap)
                    .sum::<f32>()
                    - gap;
                ui.spacing_mut().item_spacing.x = 0.0;
                ui.add_space((ui.available_width() - total).max(0.0));
                for (index, &(label, kind)) in buttons.iter().enumerate() {
                    if index > 0 {
                        ui.add_space(gap);
                    }
                    if Button::new(label, kind).show(ui).clicked() {
                        clicked = Some(index);
                    }
                }
            });
        });
    let on_backdrop = modal.backdrop_response.clicked();
    let dismissed = close || (modal.should_close() && !(keep_on_backdrop_click && on_backdrop));
    ModalResponse { clicked, dismissed }
}

/// Truncated single-line label for combo boxes so long scenario/cut names never widen the sidebar.
pub fn truncate_ellipsis(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        text.to_string()
    } else {
        let mut s: String = text.chars().take(max_chars.saturating_sub(1)).collect();
        s.push('…');
        s
    }
}
