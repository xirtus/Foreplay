//! Records one frame on a thread of its own while the game works out the next.
//!
//! The renderer goes to that thread together with a finished [`Frame`] and comes back when the
//! frame is submitted, so nothing is shared and nothing is locked: whoever holds the renderer uses
//! it. A frame then takes as long as the slower of the two halves instead of both together.

use crate::late_look::{LateMouse, LateView};
use crate::play::causal::{Meta, SplatPainter};
use crate::play::weather_fx::{RainPass, RainSeg};
use crate::play::PlayFrame;
use crate::render::{Env, Renderer};
use crate::settings::GraphicsSettings;
use crate::show::Shower;
use foreplay_render::gaussian_causal_splats::CausalGaussianSplat;
use std::ops::{Deref, DerefMut};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Arc;

/// All that is needed to record a frame, none of it the game's any more.
pub(crate) struct Frame {
    pub play: PlayFrame,
    pub splats: Vec<(CausalGaussianSplat, Meta)>,
    pub rain: (Env, Vec<RainSeg>),
    pub graphics: GraphicsSettings,
    pub late: Option<(LateView, LateMouse)>,
    pub size: [u32; 2],
    pub scale: f32,
    /// Where the finished picture goes.
    pub show: Arc<Shower>,
}

/// Something that is at home, or lent to the other thread.
pub(crate) struct Lent<T>(Option<Box<T>>);

impl<T> Lent<T> {
    pub fn new(t: T) -> Self {
        Self(Some(Box::new(t)))
    }
}

impl<T> Deref for Lent<T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.0.as_ref().expect("at home")
    }
}

impl<T> DerefMut for Lent<T> {
    fn deref_mut(&mut self) -> &mut T {
        self.0.as_mut().expect("at home")
    }
}

pub(crate) struct Drawer {
    to: Option<Sender<(Box<Renderer>, Frame)>>,
    back: Receiver<Box<Renderer>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drawer {
    pub fn start(mut splats: SplatPainter, mut rain: RainPass) -> std::io::Result<Self> {
        let (to, from) = std::sync::mpsc::channel::<(Box<Renderer>, Frame)>();
        let (home, back) = std::sync::mpsc::channel();
        let thread = std::thread::Builder::new().name("fp-draw".into()).spawn(move || {
            for (mut r, f) in from {
                splats.splats = f.splats;
                (rain.env, rain.segs) = f.rain;
                r.set_graphics(f.graphics);
                if let Some(l) = &mut r.late_look {
                    l.view = f.late;
                }
                let [w, h] = f.size;
                r.render_play_shown(&f.play, &mut [&mut splats, &mut rain], w, h, f.scale, &f.show);
                if home.send(r).is_err() {
                    return;
                }
                // what the frame leaves behind (meshes nobody else has) goes here, not on the game's time
                drop(f.play);
            }
        })?;
        Ok(Self { to: Some(to), back, thread: Some(thread) })
    }

    /// Records `frame` while `meanwhile` runs here.
    ///
    /// # Panics
    /// When the other thread did.
    pub fn draw<R>(&self, renderer: &mut Lent<Renderer>, frame: Frame, meanwhile: impl FnOnce() -> R) -> R {
        let r = renderer.0.take().expect("at home");
        self.to.as_ref().expect("until dropped").send((r, frame)).ok().expect("the drawing thread");
        let done = meanwhile();
        renderer.0 = Some(self.back.recv().expect("the drawing thread"));
        done
    }
}

impl Drop for Drawer {
    fn drop(&mut self) {
        self.to = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
