//! Town-life HUD: talk prompt, dialogue panel with numbered replies,
//! inventory and crafting panel, quest tracker, clock and toasts.

use super::Rpg;
use crate::play::HudText;
use bevy_math::Vec2;
use foreplay_rpg::ItemCategory;

const WHITE: [f32; 4] = [0.96, 0.95, 0.92, 1.0];
const DIM: [f32; 4] = [0.78, 0.78, 0.76, 0.92];
const EMBER: [f32; 4] = [0.95, 0.45, 0.25, 1.0];
const GOLD: [f32; 4] = [0.98, 0.84, 0.45, 1.0];
const GREY: [f32; 4] = [0.6, 0.6, 0.6, 0.85];

fn txt(x: f32, y: f32, size: f32, rgba: [f32; 4], s: impl Into<String>) -> HudText {
    HudText { pos: Vec2::new(x, y), size_px: size, rgba, text: s.into() }
}

/// Greedy word wrap at `width` characters.
pub fn wrap(s: &str, width: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for w in s.split_whitespace() {
        if !cur.is_empty() && cur.chars().count() + 1 + w.chars().count() > width {
            out.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(w);
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

pub fn hud(r: &Rpg) -> Vec<HudText> {
    let mut v = Vec::new();
    // clock
    let h = r.hour;
    v.push(txt(0.93, 0.035, 20.0, DIM, format!("{:02}:{:02}", h as u32 % 24, ((h.fract()) * 60.0) as u32)));

    if let Some((name, line, read)) = r.current_line() {
        // dialogue panel (lower third)
        let mut y = 0.70;
        let role = r.talking.as_ref().map_or("", |t| r.defs[t.npc].role);
        v.push(txt(0.10, y, 24.0, EMBER, format!("{name}  ·  {role}")));
        y += 0.040;
        for l in wrap(&line, 86) {
            v.push(txt(0.10, y, 21.0, WHITE, l));
            y += 0.031;
        }
        y += 0.012;
        for (n, text) in r.replies() {
            v.push(txt(0.12, y, 20.0, if read { GOLD } else { DIM }, format!("{n}.  {text}")));
            y += 0.030;
        }
        v.push(txt(0.10, 0.965, 15.0, GREY, if read { "1-9 reply" } else { "E skip   ·   1-9 reply" }));
        return v;
    }

    if let Some(i) = r.prompt {
        let d = &r.defs[i];
        v.push(txt(0.43, 0.78, 22.0, WHITE, format!("E  Talk  —  {}", d.name)));
        v.push(txt(0.43, 0.81, 16.0, DIM, d.role));
    }

    // quest tracker (top right)
    let mut y = 0.09;
    for (qid, st) in &r.quests.quests {
        if !r.quests.is_active(qid) {
            continue;
        }
        v.push(txt(0.73, y, 19.0, EMBER, st.def.title.clone()));
        y += 0.028;
        for o in &st.def.objectives {
            let done = o.is_complete();
            let count = if o.required_count > 1 { format!(" ({}/{})", o.current_count, o.required_count) } else { String::new() };
            v.push(txt(0.735, y, 16.0, if done { GREY } else { WHITE }, format!("{} {}{}", if done { "✓" } else { "•" }, o.description, count)));
            y += 0.025;
        }
        y += 0.012;
    }

    if r.inv_open {
        let mut y = 0.12;
        v.push(txt(0.06, y, 24.0, EMBER, "Pack"));
        y += 0.04;
        let coins = r.inv.count(super::content::COINS);
        v.push(txt(0.06, y, 18.0, GOLD, format!("{coins} coins")));
        y += 0.03;
        let mut items: Vec<_> = r.inv.slots.iter().filter(|s| s.item_id != super::content::COINS).collect();
        items.sort_by(|a, b| a.item_id.cmp(&b.item_id));
        if items.is_empty() {
            v.push(txt(0.06, y, 17.0, GREY, "(empty)"));
            y += 0.028;
        }
        for s in items {
            let def = r.catalog.get(&s.item_id);
            let name = def.map_or(s.item_id.clone(), |d| d.name.clone());
            let quest = def.is_some_and(|d| d.category == ItemCategory::Quest);
            v.push(txt(0.06, y, 17.0, if quest { GOLD } else { WHITE }, if s.quantity > 1 { format!("{name}  ×{}", s.quantity) } else { name }));
            y += 0.027;
        }
        y += 0.03;
        v.push(txt(0.06, y, 22.0, EMBER, "Craft"));
        y += 0.036;
        for (k, (id, label)) in r.recipe_names.iter().enumerate() {
            let rec = &r.crafting.recipes[id];
            let ok = r.crafting.can_craft(id, &r.inv, &r.tags).is_ok();
            let parts: Vec<String> = rec
                .ingredients
                .iter()
                .map(|i| format!("{} {}", i.quantity, r.catalog.get(&i.item_id).map_or(i.item_id.as_str(), |d| d.name.as_str()).to_lowercase()))
                .collect();
            v.push(txt(0.06, y, 17.0, if ok { GOLD } else { DIM }, format!("{}. {label}", k + 1)));
            y += 0.025;
            v.push(txt(0.08, y, 15.0, GREY, parts.join(" + ")));
            y += 0.03;
        }
        v.push(txt(0.06, y + 0.01, 15.0, GREY, format!("1-{} craft   ·   Tab close   ·   {} XP", r.recipe_names.len(), r.xp)));
    }

    // toasts (top centre)
    let mut y = 0.12;
    for (s, life) in &r.toasts {
        let a = life.min(1.0);
        v.push(txt(0.40, y, 20.0, [1.0, 0.93, 0.8, a], s.clone()));
        y += 0.032;
    }
    v
}

#[cfg(test)]
mod tests {
    use super::wrap;

    #[test]
    fn wrap_respects_width() {
        let w = wrap("the quick brown fox jumps over the lazy dog again and again", 16);
        assert!(w.iter().all(|l| l.chars().count() <= 16));
        assert_eq!(w.join(" "), "the quick brown fox jumps over the lazy dog again and again");
    }
}
