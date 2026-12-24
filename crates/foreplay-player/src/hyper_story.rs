// SPDX-License-Identifier: MPL-2.0
//! Shared front end to timed dialogue, guide pages, visual novel passages
//! and player choices. Only the active page is laid out.
use crate::hyper_widgets::{read, rgba};
use egui::{
    Align2, Color32 as Color, Context, FontFamily, FontId, Pos2, Rect, Stroke, TextureHandle, Vec2,
    pos2, vec2,
};
use std::{collections::BTreeMap, path::Path};

pub(crate) struct Story {
    images: BTreeMap<u32, TextureHandle>,
    buttons: Vec<Rect>,
}
fn image_uv(view: Vec2, image: Vec2) -> Rect {
    let d = (view.x / view.y) / (image.x / image.y);
    Rect::from_center_size(pos2(0.5, 0.5), vec2(d.min(1.), d.recip().min(1.)))
}
impl Story {
    pub(crate) fn load(archive: &Path, ctx: &Context) -> Result<Self, String> {
        let mut images = BTreeMap::new();
        for id in [9437, 9438] {
            let data = read(
                &archive.join(format!("scene/narrative/{id}.fpt")),
                (16 << 20) + 16,
            )?;
            images.insert(
                id,
                ctx.load_texture(
                    format!("Narrative {id}"),
                    rgba(&data)?,
                    egui::TextureOptions::LINEAR,
                ),
            );
        }
        Ok(Self {
            images,
            buttons: Vec::new(),
        })
    }
    pub(crate) fn hit(&self, pos: Pos2) -> Option<usize> {
        self.buttons.iter().position(|b| b.contains(pos))
    }
    pub(crate) fn clear(&mut self) {
        self.buttons.clear();
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn paint(
        &mut self,
        ui: &egui::Ui,
        title: &str,
        body: &str,
        options: &[String],
        cursor: usize,
        remaining: Option<f32>,
        background: Option<u32>,
    ) {
        self.clear();
        let p = ui.painter();
        let rect = ui.max_rect();
        let center = rect.center();
        let font = |weight: &str, size| FontId::new(size, FontFamily::Name(weight.into()));
        let text = |point, anchor, s: &str, size, color| {
            p.text(point, anchor, s, font("Coast", size), color)
        };
        let text_color = Color::from_rgb(241, 241, 227);
        let accent = Color::from_rgb(246, 202, 123);
        let sub = Color::from_rgb(184, 200, 210);
        let art = background.and_then(|k| self.images.get(&k));
        if let Some(tex) = art {
            p.image(
                tex.id(),
                rect,
                image_uv(rect.size(), tex.size_vec2()),
                Color::WHITE,
            );
        }
        let timed = remaining.is_some() && options.is_empty();
        if !timed {
            p.rect_filled(
                rect,
                0.,
                Color::from_black_alpha(if art.is_some() { 28 } else { 80 }),
            );
        }
        let w = if timed {
            812.
        } else if options.is_empty() {
            1010.
        } else {
            1080.
        };
        let x = center.x - w * 0.5;
        let choices = options.len().min(9);
        let gap = if choices >= 6 { 41. } else { 50. };
        let allowance = (610. - gap * choices as f32).max(114.);
        let mut size = if art.is_some() {
            23.
        } else if timed {
            20.
        } else {
            19.
        };
        let mut body_galley = p.layout(body.to_owned(), font("Coast", size), text_color, w - 76.);
        while body_galley.size().y > allowance && size > 13. {
            size -= 1.;
            body_galley = p.layout(body.to_owned(), font("Coast", size), text_color, w - 76.);
        }
        let body_height = body_galley.size().y.min(allowance);
        let h = 119. + body_height + gap * choices as f32;
        let y = (center.y + 310. - h).max(rect.top() + 8.);
        let box_ = Rect::from_min_size(pos2(x, y), vec2(w, h));
        p.rect_filled(
            box_.translate(vec2(0., 5.)),
            9.,
            Color::from_black_alpha(60),
        );
        p.rect_filled(box_, 8., Color::from_rgba_unmultiplied(9, 18, 24, 236));
        p.hline((x + 17.)..=(x + w - 17.), y, Stroke::new(1.5, accent));
        p.text(
            pos2(x + 36., y + 31.),
            Align2::LEFT_CENTER,
            title,
            font("Coast Display", 22.),
            accent,
        );
        let copy = Rect::from_min_size(pos2(x + 36., y + 57.), vec2(w - 72., body_height));
        p.with_clip_rect(copy.expand(3.))
            .galley(copy.min, body_galley, text_color);
        let tail = y + 70. + body_height;
        for (i, s) in options.iter().take(9).enumerate() {
            let r = Rect::from_min_size(
                pos2(x + 26., tail + i as f32 * gap),
                vec2(w - 52., gap - 5.),
            );
            let selected = i == cursor;
            let c = if selected { accent } else { text_color };
            p.rect_filled(
                r,
                4.,
                Color::from_white_alpha(if selected { 30 } else { 11 }),
            );
            if selected {
                p.rect_filled(Rect::from_min_size(r.min, vec2(3., r.height())), 1., accent);
            }
            text(
                r.left_center() + vec2(13., 0.),
                Align2::LEFT_CENTER,
                &(i + 1).to_string(),
                16.,
                sub,
            );
            let mut fs = 18.;
            let fit = |v| p.layout_no_wrap(s.clone(), font("Coast", v), c);
            let mut choice = fit(fs);
            while choice.size().x > r.width() - 64. && fs > 12. {
                fs -= 1.;
                choice = fit(fs);
            }
            p.with_clip_rect(r).galley(
                r.left_center() + vec2(49., -0.5 * choice.size().y),
                choice,
                c,
            );
            self.buttons.push(r);
        }
        if choices == 0 {
            self.buttons.push(box_);
        }
        let key = if timed {
            "Esc    Dismiss"
        } else if choices > 0 {
            "Up / Down    Choose         Enter    Select         Esc    Leave"
        } else {
            "Enter    Continue         Esc    Close"
        };
        text(
            box_.right_bottom() - vec2(36., 26.),
            Align2::RIGHT_CENTER,
            key,
            14.,
            sub,
        );
        if let Some(secs) = remaining {
            text(
                box_.left_bottom() + vec2(36., -26.),
                Align2::LEFT_CENTER,
                &format!("{:.1} s", secs.max(0.)),
                14.,
                sub,
            );
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn background_uses_the_center_and_preserves_aspect() {
        for size in [vec2(500., 1200.), vec2(1280., 720.), vec2(2600., 700.)] {
            let uv = image_uv(size, vec2(1600., 900.));
            assert_eq!(uv.center(), pos2(0.5, 0.5));
            assert!((uv.width() * 1600. / (uv.height() * 900.) - size.x / size.y).abs() < 1e-5);
        }
    }
}
