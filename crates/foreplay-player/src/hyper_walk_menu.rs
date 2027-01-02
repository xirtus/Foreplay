// SPDX-License-Identifier: MPL-2.0
//! Discoverable walks for the mounted project. Each opens a fresh campaign
//! on the showcase map. Only explicit player saves write a slot.
use super::*;
use crate::hyper_chart::Chart;
use egui::{Pos2, Stroke};

struct Entry {
    walk: Walk,
    title: &'static str,
    area: &'static str,
    brief: &'static str,
}
const ENTRIES: [Entry; 68] = [
    Entry {
        walk: Walk::Delivery,
        title: "First light",
        area: "Foundations",
        brief: "Meet the quest giver, collect timber, craft four planks and return for your reward.",
    },
    Entry {
        walk: Walk::Carpentry,
        title: "The carpenter",
        area: "Foundations",
        brief: "Take three freshly cut planks to a build site. Place a chair and test its collision.",
    },
    Entry {
        walk: Walk::Gathering,
        title: "A fire from scratch",
        area: "Gathering",
        brief: "Gather two sticks and two stones, then take the map shortcut and collect fiber. Assemble a campfire from your pack.",
    },
    Entry {
        walk: Walk::Workshop,
        title: "Forged and reclaimed",
        area: "Crafting",
        brief: "Smelt ore, saw planks and build a chest. Store the supplies, then recover the building materials.",
    },
    Entry {
        walk: Walk::Production,
        title: "At the sawmill",
        area: "CRAFTING",
        brief: "Reserve logs in the bench, cancel an order, then build a wall from the remaining planks.",
    },
    Entry {
        walk: Walk::Queue,
        title: "Six at a time",
        area: "Crafting",
        brief: "Fill a station’s six slots, cancel a single order and review the queue before the last planks become a wall.",
    },
    Entry {
        walk: Walk::Shortcuts,
        title: "Eight redberries",
        area: "Hotbar",
        brief: "Open a chest, inspect its contents and pin the stack to a number key.",
    },
    Entry {
        walk: Walk::Yard,
        title: "From yard to workshop",
        area: "Supply yard",
        brief: "Collect ore, coal and timber, then use the furnace and mill. Open a station with Shift+E if a nearby sign takes focus.",
    },
    Entry {
        walk: Walk::Foundry,
        title: "A foundry of your own",
        area: "Crafting",
        brief: "Set up a workbench in the yard. Saw the planks for a new smelter, then make an iron ingot and store it.",
    },
    Entry {
        walk: Walk::Counters,
        title: "Four changing colors",
        area: "Actor health",
        brief: "Step into each sphere, then back away to read its new value. Return to the first low meter and watch its last change.",
    },
    Entry {
        walk: Walk::Infirmary,
        title: "A field remedy",
        area: "SURVIVAL",
        brief: "Put together a field kit and use it to treat three conditions. Watch one wear off naturally.",
    },
    Entry {
        walk: Walk::Pantry,
        title: "Stock the pantry",
        area: "Preservation",
        brief: "Prepare two portions of meat and build a preserving bin. Store one meal and compare how quickly each portion ages.",
    },
    Entry {
        walk: Walk::Builder,
        title: "Frame and fence",
        area: "Building",
        brief: "Gather fiber, take logs from workshop storage and batch craft planks. Hang a picture and lay a curved fence.",
    },
    Entry {
        walk: Walk::Relay,
        title: "Three doors, two signals",
        area: "Event relays",
        brief: "Cross each ring to send an event. Check the doors, lamp colors and time of day, then repeat the first signal.",
    },
    Entry {
        walk: Walk::Circuits,
        title: "Lights and doors",
        area: "Interaction",
        brief: "Invert a bank of three lamps. Restore their power and open the gate.",
    },
    Entry {
        walk: Walk::Fitting,
        title: "A perfect fit",
        area: "Changing room",
        brief: "Try on a coat and hood straight from the stands. Change the outfit, add a backpack, then find the old clothes in your inventory.",
    },
    Entry {
        walk: Walk::Wardrobe,
        title: "Suit up",
        area: "Equipment",
        brief: "Visit the five equipment stands and put together a complete outfit.",
    },
    Entry {
        walk: Walk::Readout,
        title: "The name on the board",
        area: "Avatar context",
        brief: "Activate the panel and compare the controlled actor with the avatar. Walk beyond the tracking range, then look again.",
    },
    Entry {
        walk: Walk::Doe,
        title: "Standing and resting",
        area: "Physics exhibit",
        brief: "Visit the doe in the demonstration pen. Switch from the standing pose to physics, let the joints settle and restore the pose.",
    },
    Entry {
        walk: Walk::Appearance,
        title: "A change of face",
        area: "Appearance",
        brief: "Cross three pads to try both characters and restore the first. Your saved preference stays yours.",
    },
    Entry {
        walk: Walk::Progression,
        title: "Training grounds",
        area: "Levels and skills",
        brief: "Earn a level, spend an attribute point on health and practise a skill.",
    },
    Entry {
        walk: Walk::World,
        title: "A greeting on the path",
        area: "World dialogue",
        brief: "Read a greeting at the pad. Cross the route trigger, leave the area and return to hear the next line.",
    },
    Entry {
        walk: Walk::Conversation,
        title: "Echoes",
        area: "Dialogue",
        brief: "Listen to a local voice. Join a conversation, ask a question and unlock a new answer.",
    },
    Entry {
        walk: Walk::Scholar,
        title: "The scholar",
        area: "Trading",
        brief: "Pick up coins, buy four lessons and learn a new recipe. Check what stays in your pack.",
    },
    Entry {
        walk: Walk::Field,
        title: "The field kit",
        area: "Tools and food",
        brief: "Trade with four merchants, switch tools, cook a meal and turn two logs into four planks.",
    },
    Entry {
        walk: Walk::Barter,
        title: "A fair price",
        area: "Bulk trading",
        brief: "Test your spending limit, pick a custom amount, then sell back a stack. Use Shift + Enter to choose a quantity.",
    },
    Entry {
        walk: Walk::Outfitter,
        title: "The outfitter",
        area: "Wearables",
        brief: "Buy a hat, a pack, a ring and a necklace. Check the pack’s effect on your carrying capacity.",
    },
    Entry {
        walk: Walk::Library,
        title: "Collected stories",
        area: "Reading",
        brief: "Read three illustrated passages and save them in your journal. Use Shift + L to read again.",
    },
    Entry {
        walk: Walk::Swimming,
        title: "Below the surface",
        area: "Swimming",
        brief: "Jump from the deck, dive to the bottom and watch your oxygen level. Surface for air, then swim to the ramp.",
    },
    Entry {
        walk: Walk::Roll,
        title: "Roll and recover",
        area: "LOCOMOTION",
        brief: "Roll forward, recover your footing and try a sidestep. Press X on open ground.",
    },
    Entry {
        walk: Walk::Catch,
        title: "On the way down",
        area: "LOCOMOTION",
        brief: "Miss the lip of a ledge, then hold Jump to catch it and climb back up.",
    },
    Entry {
        walk: Walk::Sliding,
        title: "Down the ramps",
        area: "Locomotion",
        brief: "Sprint, enter a slide at speed and use the slopes to carry momentum.",
    },
    Entry {
        walk: Walk::Training,
        title: "Above the yard",
        area: "Traversal",
        brief: "Climb a high wall, vault a barrier and mantle a ledge. Ride the cable up to the viewing deck.",
    },
    Entry {
        walk: Walk::Respawn,
        title: "Back to the arena",
        area: "Respawn",
        brief: "Visit the team pads, start the countdown and return to a team spawn point.",
    },
    Entry {
        walk: Walk::Expedition,
        title: "From forest to sea",
        area: "Five quests",
        brief: "Start at the workshop. Complete five linked quests, vault a stand and swim back to shore.",
    },
    Entry {
        walk: Walk::Landmarks,
        title: "Along the stream",
        area: "Discovery",
        brief: "Follow the valley path. Investigate the unknown marker and find three local landmarks on the map.",
    },
    Entry {
        walk: Walk::Hints,
        title: "A prompt that goes away",
        area: "Input prompt",
        brief: "Walk past the input prompt, let it expire and return. The prompt displays the active interaction binding.",
    },
    Entry {
        walk: Walk::Bubbles,
        title: "Read the two boards",
        area: "Information bubbles",
        brief: "Find the two world markers and walk up to the boards. Read every page, including the examples with illustrations.",
    },
    Entry {
        walk: Walk::Information,
        title: "Signs along the way",
        area: "Information",
        brief: "Cross the welcome marker and explore the custom widget and all nine notification positions.",
    },
    Entry {
        walk: Walk::Pickups,
        title: "Fresh supplies",
        area: "Restocking",
        brief: "Collect three supplies. After ten seconds one returns in place and one moves to a new location.",
    },
    Entry {
        walk: Walk::KeyQuest,
        title: "The ancient key",
        area: "Quest rewards",
        brief: "Find the locked gate and follow its clues. Earn the Ancient Key, then return and cross the threshold.",
    },
    Entry {
        walk: Walk::Salvage,
        title: "Supplies from the chests",
        area: "Loot hall",
        brief: "Check three tiers of chests and use the coins you collect to buy supplies from the farmer.",
    },
    Entry {
        walk: Walk::Loadout,
        title: "Ready for the next job",
        area: "Equipment presets",
        brief: "Buy tools and a hat, save two sets with different shortcuts, then switch between them and clear the inactive slot.",
    },
    Entry {
        walk: Walk::Pack,
        title: "Sixteen pockets",
        area: "INVENTORY",
        brief: "Fit a backpack, stow your purchases and take them out again. Use Shift + E on the worn pack.",
    },
    Entry {
        walk: Walk::Larder,
        title: "Keeping supplies fresh",
        area: "Storage hall",
        brief: "Move stock through the small, medium and large containers. Compare how quickly food ages on the shelf and in the preserving bin.",
    },
    Entry {
        walk: Walk::Storage,
        title: "Dividing the spoils",
        area: "Storage",
        brief: "Take ten from a stack of fifty. Leave three in a second chest and check the other seven are safe in your pack.",
    },
    Entry {
        walk: Walk::Markers,
        title: "Between waypoints",
        area: "Quest markers",
        brief: "Walk through four triggers to reveal two destinations, then clear each from your map. Press M and L to look closer.",
    },
    Entry {
        walk: Walk::Roster,
        title: "Team colors",
        area: "Player manager",
        brief: "Visit the team hall. Change teams, balance the roster and follow the score through one practice round.",
    },
    Entry {
        walk: Walk::Cinema,
        title: "Above the island",
        area: "Cinematics",
        brief: "Follow two camera paths over the island. Watch the first to the end, then skip the second on the return flight.",
    },
    Entry {
        walk: Walk::Guides,
        title: "The sealed chest",
        area: "Field guide",
        brief: "Cross nine guide pads, collect a wild mushroom, try the storage chest and inspect the sealed one.",
    },
    Entry {
        walk: Walk::Perspective,
        title: "Through your eyes",
        area: "Cameras",
        brief: "Change shoulders, look back, switch to first person at the console and test the crouched view.",
    },
    Entry {
        walk: Walk::Footsteps,
        title: "Sound underfoot",
        area: "Surface audio",
        brief: "Cross the wet and dry grass strips, follow the rock, snow and wood lanes, then wade through shallow water.",
    },
    Entry {
        walk: Walk::Distance,
        title: "Inside the circle",
        area: "Proximity",
        brief: "Enter the nine-metre zone, wait for the smaller display to pass and cross the boundary on your way out.",
    },
    Entry {
        walk: Walk::Residents,
        title: "Along the patrol path",
        area: "Resident movement",
        brief: "Approach three residents at walking pace. Watch how each reacts to footsteps and where they go once the path clears.",
    },
    Entry {
        walk: Walk::Affiliation,
        title: "Two loyalties",
        area: "Team membership",
        brief: "Join one group, compare answers from the residents, then hold both memberships before leaving each in turn.",
    },
    Entry {
        walk: Walk::Focus,
        title: "Keep the guide in view",
        area: "Attributes",
        brief: "Focus the camera on the guide, move in an arc and release the camera again. Use the comma key to toggle focus.",
    },
    Entry {
        walk: Walk::Survey,
        title: "Mark the crossing",
        area: "Signals",
        brief: "Track a moving pack, choose a signal on the wheel and mark a wall. Both marks fade after five seconds.",
    },
    Entry {
        walk: Walk::Memory,
        title: "Remember the spring",
        area: "Memory",
        brief: "Store a memory on the first ring and use it to activate the spring. Erase it and return to the very same ring.",
    },
    Entry {
        walk: Walk::Pooling,
        title: "A hundred a second",
        area: "Object pools",
        brief: "Step onto the rings to start three timers. Fill the pool, watch it grow and walk back across the rings to return every actor.",
    },
    Entry {
        walk: Walk::Precache,
        title: "Before the first frame",
        area: "RENDERING",
        brief: "Visit the preparation exhibit and check which render pipelines are ready on your device.",
    },
    Entry {
        walk: Walk::Loading,
        title: "Between worlds",
        area: "Loading screens",
        brief: "Try five transitions. Walk in a second world, then return to the first.",
    },
    Entry {
        walk: Walk::Portals,
        title: "Through two doors",
        area: "Saved worlds",
        brief: "Carry supplies out of the caves and visit the hills beyond the island.",
    },
    Entry {
        walk: Walk::Village,
        title: "Two villages",
        area: "Level instances",
        brief: "Change the village, restore its buildings and load a separate greeting.",
    },
    Entry {
        walk: Walk::Outline,
        title: "Light and depth",
        area: "Outliner",
        brief: "Three colors, four touch switches and a gallery of moving symbols.",
    },
    Entry {
        walk: Walk::Replication,
        title: "Across the room",
        area: "REPLICATION",
        brief: "Cross four pads and carry a cube between them.",
    },
    Entry {
        walk: Walk::Network,
        title: "Count the cubes",
        area: "Network exhibit",
        brief: "Step on the pads to show one, three or five cubes in this local example.",
    },
    Entry {
        walk: Walk::Clock,
        title: "Borrowed time",
        area: "Session manager",
        brief: "Try timed and open sessions. Pause, resume and finish the local clock.",
    },
    Entry {
        walk: Walk::Market,
        title: "The long market road",
        area: "Three quests",
        brief: "Follow the clues, open the chest, travel to market and buy supplies with your earnings.",
    },
];
const EXTRAS: [Entry; 8] = [
    Entry {
        walk: Walk::Trail,
        title: "Follow the hart",
        area: "Hillside paddock",
        brief: "Find the saddle, ride out across the yard, turn and choose clear ground to dismount.",
    },
    Entry {
        walk: Walk::Chime,
        title: "On the downbeat",
        area: "Survey circuit",
        brief: "Follow the moving satchel with the comma key. Press period as the dial crosses the green arc.",
    },
    Entry {
        walk: Walk::Homestead,
        title: "A plot by the water",
        area: "Valley market",
        brief: "Stock up, tend your potato bed, root a willow cutting and catch a fish on the bank. Look for your new sites on the map.",
    },
    Entry {
        walk: Walk::Escort,
        title: "Walk with a guide",
        area: "Island crossings",
        brief: "Invite a nearby guide, ask them to wait, then set out together again. Leave their route and they will turn for home.",
    },
    Entry {
        walk: Walk::Starwheel,
        title: "Align the starwheel",
        area: "Guide's station",
        brief: "Turn a practice wheel through four settings. Align the marks, hold Space and let the mechanism settle.",
    },
    Entry {
        walk: Walk::Guard,
        title: "Deflect the pulse",
        area: "Survey circuit",
        brief: "Follow the moving pack. Time a guard, feel the recovery window and try the next pulse.",
    },
    Entry {
        walk: Walk::Gates,
        title: "Through the tide gates",
        area: "Tide gate yard",
        brief: "Raise a gate and walk beneath it. Watch it settle back onto its frame, then try the second gate.",
    },
    Entry {
        walk: Walk::Palette,
        title: "Paint with light",
        area: "Target gallery",
        brief: "Focus on a practice board and paint it with light. Let your mana recover and try the next board.",
    },
];
fn catalog(wayfarer: bool) -> &'static [Entry] {
    if wayfarer { &EXTRAS } else { &ENTRIES }
}
pub(super) fn count(wayfarer: bool) -> usize {
    catalog(wayfarer).len()
}
pub(super) const COUNT: usize = ENTRIES.len();
const COLUMN: usize = 6;
const PAGE: usize = COLUMN * 2;
const PAGES: usize = COUNT.div_ceil(PAGE);
pub(super) fn shift(selection: usize, delta: i32, by_page: bool) -> usize {
    let stride = if by_page { PAGE } else { COLUMN };
    let group = (selection / stride) as i32;
    let n = COUNT.div_ceil(stride) as i32;
    ((group + delta).rem_euclid(n) as usize * stride + selection % stride).min(COUNT - 1)
}
fn page_button(frame: Rect, page: usize) -> Rect {
    Rect::from_min_size(
        frame.center() + vec2(32. - ((PAGES - page) as f32 * 54.), -313.),
        vec2(45., 36.),
    )
}
pub(super) fn page_at(frame: Rect, pos: Pos2) -> Option<usize> {
    (0..PAGES)
        .find(|&i| page_button(frame, i).contains(pos))
        .map(|i| i * PAGE)
}
const AMBER: Color32 = Color32::from_rgb(249, 204, 128);
const PAPER: Color32 = Color32::from_rgb(245, 245, 237);
const DUSK: Color32 = Color32::from_rgb(16, 27, 35);
const DIM: Color32 = Color32::from_rgb(168, 192, 203);
fn extra_row(frame: Rect, i: usize) -> Rect {
    let step = 468. / EXTRA_PAGE as f32;
    Rect::from_min_size(
        frame.center() + vec2(-572., -196. + (i % EXTRA_PAGE) as f32 * step),
        vec2(603., step - 14.),
    )
}
const EXTRA_PAGE: usize = 5;
const EXTRA_PAGES: usize = EXTRAS.len().div_ceil(EXTRA_PAGE);

fn extra_page_button(frame: Rect, page: usize) -> Rect {
    Rect::from_min_size(
        frame.center() + vec2(-104. + page as f32 * 54., -313.),
        vec2(45., 36.),
    )
}

pub(super) fn extra_shift(selection: usize, delta: i32) -> usize {
    ((selection / EXTRA_PAGE) as i32 + delta).rem_euclid(EXTRA_PAGES as i32) as usize * EXTRA_PAGE
}

pub(super) fn extra_page_at(frame: Rect, pos: Pos2) -> Option<usize> {
    (0..EXTRA_PAGES)
        .find(|&i| extra_page_button(frame, i).contains(pos))
        .map(|i| i * EXTRA_PAGE)
}

pub(super) fn extra_hit(frame: Rect, pos: Pos2, selection: usize) -> Option<usize> {
    let start = selection / EXTRA_PAGE * EXTRA_PAGE;
    (start..(start + EXTRA_PAGE).min(EXTRAS.len())).find(|&i| extra_row(frame, i).contains(pos))
}
fn route_card(p: &egui::Painter, frame: Rect, e: &Entry, i: usize, current: bool) {
    let row = extra_row(frame, i);
    let ink = if current { AMBER } else { DIM };
    let hue = match e.walk {
        Walk::Trail => [157, 110, 62],
        Walk::Chime => [66, 112, 157],
        Walk::Escort => [151, 93, 100],
        Walk::Starwheel | Walk::Guard => [129, 106, 175],
        Walk::Gates => [88, 139, 149],
        Walk::Palette => [129, 156, 203],
        _ => [75, 137, 120],
    };
    let accent = Color32::from_rgb(hue[0], hue[1], hue[2]);
    p.rect_filled(
        row,
        9.,
        if current {
            Color32::from_rgb(53, 46, 35)
        } else {
            DUSK
        },
    );
    if current {
        p.rect_stroke(row, 9., Stroke::new(1.4, AMBER), egui::StrokeKind::Inside);
    }
    let origin = row.left_center() + vec2(70., 0.);
    let scale = (row.height() / 90.).min(1.);
    p.circle_filled(origin, 37. * scale, accent.gamma_multiply(0.34));
    p.circle_stroke(origin, 37. * scale, Stroke::new(1.5, accent));
    let line = |x: f32, y: f32, u: f32, v: f32| {
        p.line_segment(
            [origin + vec2(x, y) * scale, origin + vec2(u, v) * scale],
            Stroke::new(2., ink),
        );
    };
    match e.walk {
        Walk::Trail => {
            for s in [-1., 1.] {
                line(0., 24., s * 10., 9.);
                line(s * 10., 9., s * 8., -2.);
                line(s * 8., -2., s * 19., -11.);
                line(s * 19., -11., s * 24., -20.);
                line(s * 14., -7., s * 13., -22.);
                line(s * 8., -2., s * 6., -15.);
                line(s * 9., 4., s * 21., 2.);
                line(s * 21., 2., s * 13., 10.);
            }
        }
        Walk::Starwheel => {
            p.circle_stroke(origin, 23. * scale, Stroke::new(1.5, ink));
            p.circle_stroke(origin, 14. * scale, Stroke::new(2., ink));
            for i in 0..8 {
                let ray = egui::Vec2::angled(i as f32 * std::f32::consts::TAU / 8.);
                p.line_segment(
                    [origin + ray * (19. * scale), origin + ray * (30. * scale)],
                    Stroke::new(2., ink),
                );
            }
        }
        Walk::Escort => {
            for (x, y) in [(-10., -4.), (10., 4.)] {
                p.circle_stroke(origin + vec2(x, y - 12.) * scale, 6., Stroke::new(2., ink));
                line(x - 8., y, x + 8., y);
                line(x - 8., y, x - 8., y + 11.);
                line(x + 8., y, x + 8., y + 11.);
                line(x - 4., y + 7., x - 4., y + 20.);
                line(x + 4., y + 7., x + 4., y + 20.);
            }
        }
        Walk::Gates => {
            line(-20., 20., -20., -17.);
            line(20., 20., 20., -17.);
            line(-20., -17., 20., -17.);
            for x in [-12., -4., 4., 12.] {
                line(x, -13., x, 10.);
            }
            line(-19., 9., 19., 9.);
        }
        Walk::Chime | Walk::Guard | Walk::Palette => {
            for j in -3i32..=3 {
                let h = [22., 12., 16., 6.][j.unsigned_abs() as usize];
                let x = j as f32 * 7.;
                line(x, -h, x, h);
            }
        }
        _ => {
            line(0., 18., 0., -4.);
            for s in [-1., 1.] {
                let y = if s < 0. { 0. } else { -6. };
                line(0., y + 6., s * 13., y + 2.);
                line(s * 13., y + 2., s * 23., y - 14.);
                line(s * 23., y - 14., s * 7., y - 10.);
                line(s * 7., y - 10., 0., y + 2.);
            }
            line(-15., 19., 15., 19.);
        }
    }
    let line = |y, text: &str, font, tint| {
        p.text(
            origin + vec2(70., y * scale),
            Align2::LEFT_CENTER,
            text,
            font,
            tint,
        );
    };
    line(
        -30.,
        &format!("0{}    /    {}", i + 1, e.area.to_uppercase()),
        font(14. * scale),
        ink,
    );
    line(
        0.,
        e.title,
        FontId::new(26. * scale, FontFamily::Name("Coast Display".into())),
        PAPER,
    );
    let prompt = match e.walk {
        Walk::Trail => "N   Mount and dismount     Shift   Gallop",
        Walk::Chime => "Comma   Focus     Period   Chime",
        Walk::Palette => "Comma   Focus     Period   Paint",
        Walk::Guard => "Comma   Focus     Shift+Period   Guard",
        Walk::Gates => "Interact   Raise the gate",
        Walk::Starwheel => "Shift+F   Practice     A/D   Align",
        Walk::Escort => "Apostrophe   Invite, wait or resume",
        _ => "M   Chart     Backslash   Field work",
    };
    line(31., prompt, font(15. * scale), DIM);
    let a = row.right_center() - vec2(37., 0.);
    for y in [-7., 7.] {
        p.line_segment([a + vec2(-7., y), a], Stroke::new(2., ink));
    }
}
fn font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("Coast".into()))
}
fn trigger(frame: Rect) -> Rect {
    Rect::from_min_size(frame.left_bottom() + vec2(43., -94.), vec2(244., 55.))
}
fn row(frame: Rect, i: usize) -> Rect {
    let pitch = (476.0 / COLUMN as f32).floor();
    let i = i % PAGE;
    Rect::from_min_size(
        frame.center()
            + vec2(
                -572. + (i / COLUMN) as f32 * 307.,
                -200. + pitch * (i % COLUMN) as f32,
            ),
        vec2(296., pitch - 8.),
    )
}
pub(super) fn hit(frame: Rect, pos: Pos2, home: bool, selection: usize) -> Option<usize> {
    if home {
        return trigger(frame).contains(pos).then_some(4);
    }
    let first = selection / PAGE * PAGE;
    (first..(first + PAGE).min(COUNT)).find(|i| row(frame, *i).contains(pos))
}
pub(super) fn badge(ui: &egui::Ui, selected: bool) {
    let r = trigger(ui.max_rect());
    let p = ui.painter();
    p.rect_filled(r, 9., if selected { AMBER } else { DUSK });
    let badge = Rect::from_center_size(r.left_center() + vec2(33., 0.), vec2(36., 29.));
    p.rect_filled(badge, 4., if selected { DUSK } else { AMBER });
    p.text(
        badge.center(),
        Align2::CENTER_CENTER,
        "F2",
        font(14.),
        if selected { AMBER } else { DUSK },
    );
    p.text(
        r.left_center() + vec2(64., 0.),
        Align2::LEFT_CENTER,
        "Guided walks",
        font(18.),
        if selected { DUSK } else { PAPER },
    );
    let c = r.right_center() - vec2(23., 0.);
    for y in [-4., 4.] {
        p.line_segment(
            [c + vec2(-4., y), c],
            Stroke::new(1.5, if selected { DUSK } else { AMBER }),
        );
    }
}
pub(super) fn paint(
    ui: &egui::Ui,
    project: &Project,
    game: &Campaign,
    chart: Option<&Chart>,
    selection: usize,
    wayfarer: bool,
) {
    let items = catalog(wayfarer);
    let frame = ui.max_rect();
    let p = ui.painter();
    let at = |x, y| frame.center() + vec2(x, y);
    p.rect_filled(frame, 0., Color32::from_rgb(7, 16, 23));
    let title = |pos, s: &str, n, tint| {
        p.text(pos, Align2::LEFT_CENTER, s, font(n), tint);
    };
    title(
        at(-572., -292.),
        if wayfarer {
            "Wayfarer walks"
        } else {
            "Guided walks"
        },
        38.,
        PAPER,
    );
    title(
        at(-572., -241.),
        "Start fresh. Use movement keys to take control at any time.",
        17.,
        DIM,
    );
    let stride = if wayfarer { EXTRA_PAGE } else { PAGE };
    let page = selection / stride;
    {
        let tab_rect = if wayfarer {
            extra_page_button
        } else {
            page_button
        };
        for i in 0..items.len().div_ceil(stride) {
            let tab = tab_rect(frame, i);
            let on = i == page;
            p.rect_filled(tab, 6., if on { AMBER } else { DUSK });
            p.text(
                tab.center(),
                Align2::CENTER_CENTER,
                format!("{:02}", i + 1),
                font(16.),
                if on { DUSK } else { PAPER },
            );
        }
        p.text(
            tab_rect(frame, 0).left_center() - vec2(16., 0.),
            Align2::RIGHT_CENTER,
            format!("{} walks", items.len()),
            font(15.),
            DIM,
        );
    }
    for (i, entry) in items.iter().enumerate().skip(page * stride).take(stride) {
        let current = i == selection;
        if wayfarer {
            route_card(p, frame, entry, i, current);
            continue;
        }
        let r = row(frame, i);
        let a = r.left_center();
        p.rect_filled(
            r,
            7.,
            if current {
                Color32::from_rgb(56, 50, 39)
            } else {
                DUSK
            },
        );
        if current {
            p.rect_filled(Rect::from_min_size(r.min, vec2(3., r.height())), 2., AMBER);
        }
        title(
            a + vec2(15., 0.),
            &format!("{:02}", i + 1),
            15.,
            if current { AMBER } else { DIM },
        );
        title(
            a + vec2(50., -9.),
            entry.title,
            17.,
            if current { AMBER } else { PAPER },
        );
        p.text(
            a + vec2(50., 11.),
            Align2::LEFT_CENTER,
            entry.area,
            font(13.),
            DIM,
        );
    }
    title(
        at(-572., 305.),
        "Arrows    Select       Tab    Next page       Enter    Start       Esc    Back",
        15.,
        AMBER,
    );
    let e = &items[selection];
    let panel = Rect::from_min_max(at(72., -320.), at(570., 323.));
    p.rect_filled(panel, 12., DUSK);
    let center = at(321., -106.);
    if let (Some(chart), Some(atlas), Ok(id)) =
        (chart, game.atlas.as_ref(), project.resolve(e.walk.start()))
        && let Some(a) = game.arrivals.iter().find(|a| a.level == id)
    {
        let map = Rect::from_center_size(center, vec2(410., 410.));
        p.image(
            chart.image(),
            map,
            Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)),
            Color32::WHITE,
        );
        let [u, v] = atlas.uv(a.position);
        let point = map.min + vec2(u, v) * map.width();
        p.circle_filled(point, 16., Color32::from_black_alpha(133));
        p.circle_stroke(point, 13., Stroke::new(2., AMBER));
        p.circle_filled(point, 5., PAPER);
    } else if e.walk.standalone() {
        // Standalone demos have no valid coordinate on the island atlas.
        let field = Rect::from_center_size(center, vec2(432., 346.));
        p.rect_filled(field, 9., Color32::from_rgb(10, 21, 28));
        for j in 0..4 {
            let tint = [
                Color32::from_rgb(122, 214, 221),
                AMBER,
                Color32::from_rgb(240, 157, 132),
                Color32::from_rgb(154, 209, 153),
            ][j];
            let o = center + vec2((j as f32 - 1.5) * 86., -40.);
            p.circle_stroke(o, 34., Stroke::new(1.4, tint));
            p.circle_filled(o - vec2(0., 9.), 9., tint);
            p.rect_filled(
                Rect::from_center_size(o + vec2(0., 10.), vec2(31., 13.)),
                6.,
                tint,
            );
            p.text(
                o + vec2(0., 54.),
                Align2::CENTER_CENTER,
                format!("0{}", j + 1),
                font(16.),
                tint,
            );
        }
        p.text(
            center + vec2(0., 98.),
            Align2::CENTER_CENTER,
            "Standalone level",
            font(18.),
            PAPER,
        );
    }
    title(at(106., 125.), "STARTING POINT", 13., AMBER);
    title(at(106., 166.), e.title, 27., PAPER);
    let body = p.layout(e.brief.into(), font(17.), DIM, 422.);
    p.galley(at(106., 199.), body, DIM);
    title(
        at(106., 290.),
        "F3   Light     F4   Weather     F6   Style     F1   HUD",
        14.,
        AMBER,
    );
}
impl View {
    // A level outside the island needs its own world-bound renderer, lights,
    // residents and collision. Validate the destination first, keep Project,
    // Sound, Inspect, and Slots in place, and release the old Campaign,
    // Renderer, GPU buffers/textures, and overlays BEFORE constructing the
    // replacement so two full worlds never coexist in RAM/VRAM.
    pub(super) fn swap_scene(&mut self, walk: Option<Walk>) -> Result<(), String> {
        self.swap_scene_level(walk, "showcase")
    }
    pub(super) fn swap_level(&mut self, level: &str) -> Result<(), String> {
        self.swap_scene_level(None, level)
    }
    fn swap_scene_level(&mut self, walk: Option<Walk>, level: &str) -> Result<(), String> {
        self.swap_scene_level_with(walk, level, Self::load_scene_parts)
    }

    fn swap_scene_level_with<F>(
        &mut self,
        walk: Option<Walk>,
        level: &str,
        load: F,
    ) -> Result<(), String>
    where
        F: FnOnce(
            &wgpu::Device,
            &wgpu::Queue,
            wgpu::TextureFormat,
            Options,
            &Project,
            Option<(bool, bool)>,
            bool,
        ) -> Result<SceneParts, String>,
    {
        let mut config = self.config.clone();
        config.walk = walk;
        config.arrival = None;
        config.level = level.into();
        config.vistas = false;
        config.golden = Some(self.prefs.live.options.golden);

        let mut probe = config.clone();
        Self::validate_and_resolve_level(&self.project, &mut probe)?;

        let fallback_config = self.config.clone();
        let fallback_page = self.page;
        let fallback_selection = self.selection;
        let reuse_prefs = (self.prefs.live.secondary, self.prefs.live.options.golden);
        let (d, q, fmt) = self.scene_device.clone();
        let saved_campaign = self.game.capture_swap_state();
        let fallback_tour = self.tour.take();

        // Free old GPU + CPU world memory before allocating the next level.
        self.release_world_for_swap(&d);

        match load(&d, &q, fmt, config, &self.project, Some(reuse_prefs), false) {
            Ok(parts) => {
                drop(saved_campaign);
                drop(fallback_tour);
                self.install_scene_parts(parts)?;
                if walk.is_none() {
                    self.switch(Page::Home);
                }
                Ok(())
            }
            Err(err) => {
                match Self::load_scene_parts(
                    &d,
                    &q,
                    fmt,
                    fallback_config,
                    &self.project,
                    Some(reuse_prefs),
                    true,
                ) {
                    Ok(mut prev) => {
                        let restore_err = prev
                            .game
                            .restore_swap_state(&self.project, saved_campaign)
                            .err();
                        if prev.tour.is_none() {
                            prev.tour = fallback_tour;
                        }
                        self.install_scene_parts(prev)?;
                        self.switch(fallback_page);
                        self.selection = fallback_selection;
                        match restore_err {
                            Some(re) => Err(format!("{err}; state restore failed: {re}")),
                            None => Err(err),
                        }
                    }
                    Err(re) => Err(format!("{err}; rollback failed: {re}")),
                }
            }
        }
    }
    // Exercise a full renderer swap through the same shelf and pause inputs.
    // The gallery stays on its main map. The hall has a separate receipt.
    pub(super) fn test_standalone_walk(&mut self) -> Result<(), String> {
        use KeyCode::*;
        let slot = self.slots.local.clone();
        let golden = self.prefs.live.options.golden;
        let index = ENTRIES
            .iter()
            .position(|e| e.walk == Walk::Roster)
            .ok_or("Team hall unavailable")?;
        for _ in index..COUNT - 1 {
            self.input(ArrowUp, true)?;
        }
        self.input(Enter, true)?;
        if self.page != Page::Game
            || self.game.map != self.project.resolve(Walk::Roster.start())?
            || self.tour.is_none()
            || self.slots.local != slot
            || self.prefs.live.options.golden != golden
        {
            return Err("Walk switch failed to load the team hall".into());
        }
        self.simulate(1. / 60.)?;
        let (d, q, _) = self.scene_device.clone();
        let target = hyper_draw::target(&d, 1280, 720);
        self.paint(&d, &q, &target)?;
        if self.renderer.stats().1 != self.game.counts().instances as usize {
            return Err("Unresolved team hall mesh".into());
        }
        self.input(Tab, true)?;
        self.input(ArrowUp, true)?;
        self.input(Enter, true)?;
        if self.page != Page::Home
            || self.game.map != self.project.showcase
            || self.slots.local != slot
            || self.prefs.live.options.golden != golden
        {
            return Err("Could not return from the team hall".into());
        }
        self.input(F2, true)?;
        self.input(ArrowUp, true)?;
        if self.page != Page::Walks || self.selection + 1 != COUNT {
            return Err("Walk shelf lost after level switch".into());
        }
        Ok(())
    }

    pub(super) fn begin_walk(&mut self, index: usize) -> Result<(), String> {
        let walk = catalog(self.config.wayfarer)
            .get(index)
            .ok_or("Missing walk")?
            .walk;
        if walk.standalone() {
            return self.swap_scene(Some(walk));
        }
        if self.game.map == crate::hyper_survival_world::MAP_ID_CAVE_BLOCKOUT {
            self.ensure_showcase()?;
        }
        if self.game.map != self.project.showcase {
            return Err("Open the showcase for guided walks".into());
        }
        let name = self.project.resolve(walk.start())?.to_string();
        let fresh = || {
            let mut game = Campaign::open(
                &self.config.archive,
                &self.project,
                self.project.showcase,
                Some(&name),
            )?;
            attach_profile_extra_floor(self.config.profile, &mut game);
            if walk.wayfarer() {
                game.enable_wayfarer(&self.project)?;
            } else if walk == Walk::Progression {
                game.enable_player_level_clock()?;
            }
            Ok(game)
        };
        let tour = Tour::load(walk, &self.project, fresh)?;
        let game = fresh()?;
        self.game = game;
        self.sync_body(true);
        self.renderer.link.leave();
        self.renderer.follow = None;
        self.renderer.reset_residents();
        self.zoom = self.prefs.live.options.zoom;
        self.keys.walking = self.prefs.live.options.walk;
        self.passage = Default::default();
        self.tour = Some(tour);
        self.notice = None;
        self.switch(Page::Game);
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn current_rss_mb() -> f64 {
        let pid = std::process::id().to_string();
        let out = std::process::Command::new("ps")
            .args(["-o", "rss=", "-p", &pid])
            .output()
            .ok();
        let kb: f64 = out
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0.0);
        kb / 1024.0
    }

    #[test]
    fn resolve_level_config_accepts_resolved_guided_walks_for_rollback() {
        let json = serde_json::json!({
            "schema": "foreplay.mounted_world/1",
            "property_sha256": "0".repeat(64),
            "startup": { "GameDefaultMap": 1, "ServerDefaultMap": 2 },
            "classes": {},
            "maps": [
                { "id": 1, "mode_id": 0, "mode": "", "source": "Map_MainMenu_GDS-C", "pivot": [0., 0., 0.], "name": "Map_MainMenu_GDS-C", "actors": [] },
                { "id": 2, "mode_id": 0, "mode": "", "source": "Map_GDS-C_Showcase", "pivot": [0., 0., 0.], "name": "Map_GDS-C_Showcase", "actors": [] },
                { "id": 3, "mode_id": 0, "mode": "", "source": "LI_OMF_Player_Manager", "pivot": [0., 0., 0.], "name": "LI_OMF_Player_Manager", "actors": [] },
                { "id": 4, "mode_id": 0, "mode": "", "source": "LI_Levels", "pivot": [0., 0., 0.], "name": "LI_Levels", "actors": [] }
            ]
        });
        let project = Project::decode(&serde_json::to_vec(&json).unwrap()).unwrap();

        let base_opts = |walk: Walk| Options {
            profile: AssetProfile::Hyper,
            overrides: AssetResolver::hyper(),
            archive: PathBuf::new(),
            root: PathBuf::new(),
            level: "showcase".into(),
            arrival: None,
            walk: Some(walk),
            vistas: false,
            wayfarer: false,
            time: "noon".into(),
            weather: None,
            golden: None,
            isolated: true,
            record_inputs: false,
            muted: true,
            instinct: None,
        };

        // Standalone guided walk: raw config resolves to its standalone level,
        // which raw validation rejects on rollback but already_resolved accepts.
        let mut standalone = base_opts(Walk::Roster);
        let (id, menu, start_map) =
            View::resolve_level_config(&project, &mut standalone, false).unwrap();
        assert_eq!((id, menu, start_map), (3, false, 3));
        assert_eq!(standalone.level, Walk::Roster.start());
        assert!(View::resolve_level_config(&project, &mut standalone.clone(), false).is_err());
        let (rb_id, rb_menu, rb_start) =
            View::resolve_level_config(&project, &mut standalone, true).unwrap();
        assert_eq!((rb_id, rb_menu, rb_start), (3, false, 3));

        // Showcase guided walk: raw config synthesizes arrival, which raw
        // validation rejects on rollback but already_resolved accepts.
        let mut guided = base_opts(Walk::Progression);
        let (id, menu, start_map) =
            View::resolve_level_config(&project, &mut guided, false).unwrap();
        assert_eq!((id, menu, start_map), (2, false, 2));
        assert_eq!(guided.level, "showcase");
        assert_eq!(guided.arrival.as_deref(), Some("4"));
        assert!(View::resolve_level_config(&project, &mut guided.clone(), false).is_err());
        let (rb_id, rb_menu, rb_start) =
            View::resolve_level_config(&project, &mut guided, true).unwrap();
        assert_eq!((rb_id, rb_menu, rb_start), (2, false, 2));
        assert_eq!(guided.arrival.as_deref(), Some("4"));
    }

    #[test]
    #[ignore = "requires private Hyper mount and render device"]
    fn mounted_swap_scene_rollback_preserves_walk_and_progress() -> Result<(), String> {
        let gpu = foreplay_render::WgpuRenderDevice::new_or_fallback();
        let d = gpu.device().ok_or("GPU required")?;
        let q = gpu.queue().ok_or("Queue required")?;

        // 1) Standalone guided walk rollback keeps ViewSlot<Renderer> populated.
        let mut roster_opts = Options::parse(&[
            "foreplay-player".into(),
            "--hyper".into(),
            "showcase".into(),
        ])?;
        roster_opts.walk = Some(Walk::Roster);
        let mut roster_view = View::new(d, q, wgpu::TextureFormat::Rgba8Unorm, roster_opts)?;
        let expected_roster_map = roster_view.game.map;
        let err = roster_view
            .swap_scene_level_with(None, "showcase", |_, _, _, _, _, _, _| {
                Err("injected load failure".into())
            })
            .unwrap_err();
        assert_eq!(err, "injected load failure");
        assert_eq!(roster_view.game.map, expected_roster_map);
        let _ = roster_view.renderer.actor.is_secondary(); // ViewSlot must be populated

        // 2) Showcase progress (tick, pos, inventory, digest) survives failed walk load.
        let showcase_opts = Options::parse(&[
            "foreplay-player".into(),
            "--hyper".into(),
            "showcase".into(),
        ])?;
        let mut view = View::new(d, q, wgpu::TextureFormat::Rgba8Unorm, showcase_opts)?;
        let start_pos = view.game.player.position;
        for _ in 0..12 {
            view.game.step(foreplay_player::hyper::session::Command {
                movement: [0., 0., 1.],
                look: [0.05, 0.],
                ..foreplay_player::hyper::session::Command::default()
            })?;
        }
        let item = view
            .game
            .pickup_parts
            .iter()
            .find_map(|(_, id)| {
                let n = view.game.world.scene.nodes.get(id)?;
                let foreplay_ir::IrValue::Vec3(p) = n.properties.get("position")? else {
                    return None;
                };
                (view.game.play.pickup_claim(bevy_math::Vec3::from_array(*p)) == Some(*id))
                    .then_some(*id)
            })
            .ok_or("No pickup item in showcase")?;
        view.game.shared_pickup(item, true)?;
        let expected_tick = view.game.tick;
        let expected_pos = view.game.player.position;
        let expected_bag = serde_json::to_vec(&view.game.play.hero().bag.slots).unwrap();
        let expected_digest = view.game.digest();
        assert!(expected_tick > 0);
        assert!(expected_pos.distance(start_pos) > 0.05);
        assert!(!view.game.play.hero().bag.slots.is_empty());

        view.switch(Page::Walks);
        view.selection = 2;
        let err = view
            .swap_scene_level_with(Some(Walk::Roster), "showcase", |_, _, _, _, _, _, _| {
                Err("injected standalone walk failure".into())
            })
            .unwrap_err();
        assert_eq!(err, "injected standalone walk failure");
        assert_eq!(view.page, Page::Walks);
        assert_eq!(view.selection, 2);
        assert_eq!(view.game.tick, expected_tick);
        assert_eq!(view.game.player.position, expected_pos);
        assert_eq!(
            serde_json::to_vec(&view.game.play.hero().bag.slots).unwrap(),
            expected_bag
        );
        assert_eq!(view.game.digest(), expected_digest);
        let _ = view.renderer.actor.is_secondary(); // ViewSlot must be populated
        Ok(())
    }

    #[test]
    #[ignore = "requires private Hyper mount and render device"]
    fn mounted_swap_scene_bench() -> Result<(), String> {
        let gpu = foreplay_render::WgpuRenderDevice::new_or_fallback();
        let d = gpu.device().ok_or("GPU required")?;
        let q = gpu.queue().ok_or("Queue required")?;
        let options = Options::parse(&[
            "foreplay-player".into(),
            "--hyper".into(),
            "menu".into(),
        ])?;
        let t0 = std::time::Instant::now();
        let mut view = View::new(d, q, wgpu::TextureFormat::Rgba8Unorm, options)?;
        let proj_ptr = &view.project as *const Project;
        let sound_ptr = view.sound.as_deref().map(|s| s as *const _);
        let boot_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let rss_boot = current_rss_mb();

        let steps: &[(&str, fn(&mut View) -> Result<(), String>)] = &[
            ("cave_to_gdsc", |v| v.swap_level("Map_GDS-C")),
            ("gdsc_to_roster", |v| v.swap_scene(Some(Walk::Roster))),
            ("roster_to_gdsc", |v| v.swap_scene(None)),
            ("gdsc_to_cave", |v| v.swap_level("menu")),
            ("cave_to_gdsc_2", |v| v.swap_level("Map_GDS-C")),
        ];
        println!("BOOT_CAVE={boot_ms:.1}ms RSS={rss_boot:.1}MB map={}", view.game.map);
        for (label, f) in steps {
            let t = std::time::Instant::now();
            f(&mut view)?;
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            assert!(
                std::ptr::eq(&view.project, proj_ptr),
                "Project must be reused in place"
            );
            assert_eq!(
                view.sound.as_deref().map(|s| s as *const _),
                sound_ptr,
                "Sound must be reused in place"
            );
            println!("{label}={ms:.1}ms RSS={:.1}MB map={}", current_rss_mb(), view.game.map);
        }
        println!("REUSED=project:true,sound:true");
        Ok(())
    }

    #[test]
    fn all_items_have_distinct_hit_regions() {
        for size in [vec2(1280., 720.), vec2(1710., 720.), vec2(1280., 1240.)] {
            let rect = Rect::from_min_size(Pos2::ZERO, size);
            assert_eq!(hit(rect, trigger(rect).center(), true, 0), Some(4));
            for (i, entry) in EXTRAS.iter().enumerate() {
                assert!(entry.walk.wayfarer());
                assert_eq!(
                    extra_page_at(rect, extra_page_button(rect, i / EXTRA_PAGE).center()),
                    Some(i / EXTRA_PAGE * EXTRA_PAGE)
                );
                assert!(extra_shift(i, 1) < EXTRAS.len());
                let r = extra_row(rect, i);
                assert!(rect.contains_rect(r));
                assert_eq!(extra_hit(rect, r.center(), i), Some(i));
                assert_eq!(extra_hit(rect, r.center_bottom() + vec2(0., 5.), i), None);
            }
            assert!(ENTRIES.iter().all(|e| !e.walk.wayfarer()));
            for i in 0..COUNT {
                assert_eq!(
                    page_at(rect, page_button(rect, i / PAGE).center()),
                    Some(i / PAGE * PAGE)
                );
                for j in [-1, 1] {
                    for page in [true, false] {
                        assert!(shift(i, j, page) < COUNT);
                    }
                }
                assert!(rect.contains_rect(row(rect, i)));
                assert_eq!(hit(rect, row(rect, i).center(), false, i), Some(i));
                assert_eq!(
                    hit(rect, row(rect, i).right_bottom() + vec2(0., 2.), false, i),
                    None
                );
            }
        }
    }
}
