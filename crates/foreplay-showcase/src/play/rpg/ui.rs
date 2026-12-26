//! Town-life HUD: talk prompt, dialogue panel with numbered replies,
//! inventory and crafting panel, quest tracker, clock and toasts.

use super::Rpg;
use crate::play::hud::text_width;
use crate::play::screen::*;
use bevy_math::Vec2;
use foreplay_rpg::ItemCategory;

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

pub fn show(r: &Rpg, s: &mut Screen) {
    s.time(r.hour);
    if let Some((name, line, read)) = r.current_line() {
        dialogue(r, s, &name, &line, read);
        return;
    }
    if let Some(i) = r.prompt {
        let d = &r.defs[i];
        s.key(LOW, Vec2::new(0.0, -240.0), "E", &format!("Talk to {}", d.name), 1.0);
        s.text(LOW, Vec2::new(0.0, -194.0), 20.0, Align::Centre, QUIET, d.role);
    }

    // what there is to do (right, under the clock)
    let mut y = MARGIN + 62.0;
    for (qid, st) in &r.quests.quests {
        if !r.quests.is_active(qid) {
            continue;
        }
        s.text(RIGHT_TOP, Vec2::new(-MARGIN, y), 24.0, Align::Right, GOLD, st.def.title.clone());
        y += 34.0;
        for o in &st.def.objectives {
            let done = o.is_complete();
            let count = if o.required_count > 1 { format!("  {} of {}", o.current_count, o.required_count) } else { String::new() };
            s.text(RIGHT_TOP, Vec2::new(-MARGIN - 24.0, y), 20.0, Align::Right, if done { faded(QUIET, 0.7) } else { PAPER }, format!("{}{count}", o.description));
            let at = Vec2::new(-MARGIN - 6.0, y);
            if done {
                s.line(RIGHT_TOP, at + Vec2::new(-6.0, 0.0), at + Vec2::new(-2.0, 5.0), 2.6, LEAF);
                s.line(RIGHT_TOP, at + Vec2::new(-2.0, 5.0), at + Vec2::new(6.0, -6.0), 2.6, LEAF);
            } else {
                s.ring(RIGHT_TOP, at, 5.0, 2.0, PAPER);
            }
            y += 29.0;
        }
        y += 16.0;
    }
    if r.inv_open {
        pack(r, s);
    }
    for (k, (t, life)) in r.toasts.iter().enumerate() {
        s.news(TOP, Vec2::new(0.0, 210.0 + 52.0 * k as f32), faded(PAPER, life.min(1.0)), t);
    }
}

/// Somebody speaks (low across the screen), and what the player may answer.
fn dialogue(r: &Rpg, s: &mut Screen, name: &str, line: &str, read: bool) {
    const HALF: f32 = 560.0;
    let lines = wrap(line, 82);
    let replies = r.replies();
    let high = 116.0 + lines.len() as f32 * 36.0 + replies.len() as f32 * 38.0;
    let top = -MARGIN - high;
    s.fill(LOW, Vec2::new(-HALF - 36.0, top), Vec2::new(2.0 * HALF + 72.0, high), 18.0, faded(NIGHT, 1.55));
    s.fill(LOW, Vec2::new(-HALF - 36.0, top + 18.0), Vec2::new(4.0, high - 36.0), 2.0, EMBER);
    let mut y = top + 36.0;
    s.text(LOW, Vec2::new(-HALF, y), 29.0, Align::Left, EMBER, name);
    let role = r.talking.as_ref().map_or("", |t| r.defs[t.npc].role);
    s.text(LOW, Vec2::new(-HALF + text_width(name, 29.0) + 14.0, y + 2.0), 20.0, Align::Left, QUIET, role);
    s.text(LOW, Vec2::new(HALF, y + 2.0), 18.0, Align::Right, QUIET, if read || replies.is_empty() { "" } else { "E  skip" });
    y += 44.0;
    for l in lines {
        s.text(LOW, Vec2::new(-HALF, y), 25.0, Align::Left, PAPER, l);
        y += 36.0;
    }
    y += 12.0;
    for (n, t) in replies {
        let a = if read { 1.0 } else { 0.55 };
        s.fill(LOW, Vec2::new(-HALF, y - 14.0), Vec2::new(28.0, 28.0), 6.0, faded(GOLD, a));
        s.text(LOW, Vec2::new(-HALF + 14.0, y), 19.0, Align::Centre, [0.06, 0.08, 0.1, a], format!("{n}"));
        s.text(LOW, Vec2::new(-HALF + 42.0, y), 23.0, Align::Left, faded(PAPER, a), t);
        y += 38.0;
    }
}

/// What the player carries and can make of it (left).
fn pack(r: &Rpg, s: &mut Screen) {
    let mut items: Vec<_> = r.inv.slots.iter().filter(|i| i.item_id != super::content::COINS).collect();
    items.sort_by(|a, b| a.item_id.cmp(&b.item_id));
    let (x, wide) = (MARGIN, 580.0);
    let high = 250.0 + items.len().max(1) as f32 * 31.0 + r.recipe_names.len() as f32 * 60.0;
    let top = MARGIN + 60.0;
    s.fill(LEFT_TOP, Vec2::new(x, top), Vec2::new(wide, high), 18.0, faded(NIGHT, 1.75));
    let (l, right) = (x + 30.0, x + wide - 30.0);
    let mut y = top + 40.0;
    s.text(LEFT_TOP, Vec2::new(l, y), 30.0, Align::Left, PAPER, "Pack");
    s.text(LEFT_TOP, Vec2::new(right, y), 22.0, Align::Right, GOLD, format!("{} coins", r.inv.count(super::content::COINS)));
    y += 46.0;
    if items.is_empty() {
        s.text(LEFT_TOP, Vec2::new(l, y), 21.0, Align::Left, QUIET, "Nothing yet");
        y += 31.0;
    }
    for i in items {
        let def = r.catalog.get(&i.item_id);
        let name = def.map_or(i.item_id.clone(), |d| d.name.clone());
        let quest = def.is_some_and(|d| d.category == ItemCategory::Quest);
        s.text(LEFT_TOP, Vec2::new(l, y), 21.0, Align::Left, if quest { GOLD } else { PAPER }, name);
        if i.quantity > 1 {
            s.text(LEFT_TOP, Vec2::new(right, y), 21.0, Align::Right, QUIET, format!("{}", i.quantity));
        }
        y += 31.0;
    }
    y += 26.0;
    s.text(LEFT_TOP, Vec2::new(l, y), 26.0, Align::Left, PAPER, "Make");
    y += 42.0;
    for (k, (id, label)) in r.recipe_names.iter().enumerate() {
        let rec = &r.crafting.recipes[id];
        let a = if r.crafting.can_craft(id, &r.inv, &r.tags).is_ok() { 1.0 } else { 0.5 };
        let parts: Vec<String> = rec.ingredients.iter().map(|i| format!("{} {}", i.quantity, r.catalog.get(&i.item_id).map_or(i.item_id.as_str(), |d| d.name.as_str()).to_lowercase())).collect();
        s.fill(LEFT_TOP, Vec2::new(l, y - 14.0), Vec2::new(28.0, 28.0), 6.0, faded(GOLD, a));
        s.text(LEFT_TOP, Vec2::new(l + 14.0, y), 19.0, Align::Centre, [0.06, 0.08, 0.1, a], format!("{}", k + 1));
        s.text(LEFT_TOP, Vec2::new(l + 42.0, y), 21.0, Align::Left, faded(PAPER, a), label.to_string());
        s.text(LEFT_TOP, Vec2::new(l + 42.0, y + 25.0), 17.0, Align::Left, QUIET, parts.join(" + "));
        y += 60.0;
    }
    let eat = r.next_bite().map_or(String::new(), |(_, name, _)| format!("     E  eat: {}", name.to_lowercase()));
    s.text(LEFT_TOP, Vec2::new(l, y + 8.0), 18.0, Align::Left, QUIET, format!("Tab  close{eat}"));
    s.text(LEFT_TOP, Vec2::new(right, y + 8.0), 18.0, Align::Right, QUIET, format!("{} experience", r.xp));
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
