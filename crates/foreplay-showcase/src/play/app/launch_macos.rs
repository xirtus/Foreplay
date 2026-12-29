// SPDX-License-Identifier: GPL-3.0-only
//! AppKit otherwise sees an invisible window and an idle event loop while
//! the game is cooking. On a busy Mac it can throttle every worker after
//! ~30 seconds. Give the user a real status window they can close. Keep
//! startup off the game surface and release the activity on handoff.

use super::WindowProgress;
use objc2::{
    MainThreadMarker, MainThreadOnly,
    rc::Retained,
    runtime::{NSObjectProtocol, ProtocolObject},
};
use objc2_app_kit::{
    NSColor, NSFont, NSProgressIndicator, NSProgressIndicatorStyle, NSTextField, NSView,
};
use objc2_foundation::{NSActivityOptions, NSPoint, NSProcessInfo, NSRect, NSSize, NSString};
use std::time::{Duration, Instant};
use winit::{
    dpi::LogicalSize,
    event_loop::ActiveEventLoop,
    raw_window_handle::{HasWindowHandle, RawWindowHandle},
    window::{Theme, Window, WindowAttributes, WindowButtons},
};

pub(super) struct Launch {
    token: Retained<ProtocolObject<dyn NSObjectProtocol>>,
    began: Instant,
    panel: Option<Panel>,
    last_update: Option<(u64, bool)>,
}

impl Launch {
    pub(super) fn begin() -> Self {
        let token = NSProcessInfo::processInfo().beginActivityWithOptions_reason(
            NSActivityOptions::UserInitiatedAllowingIdleSystemSleep,
            &NSString::from_str("Preparing the first game frame"),
        );
        Self {
            token,
            began: Instant::now(),
            panel: None,
            last_update: None,
        }
    }

    pub(super) fn update(&mut self, el: &ActiveEventLoop, title: &str, work: &WindowProgress) {
        let elapsed = self.began.elapsed();
        let now = elapsed.as_secs();
        let closing = work.cancelled();
        // Fast launches should never flash a progress window. A failed
        // auxiliary window is non-fatal and is never retried in the loop.
        if elapsed < Duration::from_millis(600) || self.last_update == Some((now, closing)) {
            return;
        }
        if self.last_update.is_none() && !closing {
            self.panel = Panel::open(el, title);
        }
        self.last_update = Some((now, closing));
        if let Some(panel) = &self.panel {
            let phase = if closing {
                "Cancelling launch…"
            } else {
                *work.phase.lock().unwrap_or_else(|e| e.into_inner())
            };
            panel.phase.setStringValue(&NSString::from_str(phase));
            panel.elapsed.setStringValue(&NSString::from_str(&format!(
                "Foreplay    ·    {}:{:02}",
                now / 60,
                now % 60
            )));
        }
    }
}

impl Drop for Launch {
    fn drop(&mut self) {
        // SAFETY: this private token comes from beginActivity on this
        // process and ends exactly once, including on errors and quit.
        unsafe { NSProcessInfo::processInfo().endActivity(&self.token) }
    }
}

struct Panel {
    _window: Window,
    phase: Retained<NSTextField>,
    elapsed: Retained<NSTextField>,
    spinner: Retained<NSProgressIndicator>,
}

impl Panel {
    fn open(el: &ActiveEventLoop, title: &str) -> Option<Self> {
        let main = MainThreadMarker::new()?;
        let attrs = WindowAttributes::default()
            .with_title(title)
            .with_visible(false)
            .with_active(false)
            .with_theme(Some(Theme::Dark))
            .with_resizable(false)
            .with_enabled_buttons(WindowButtons::CLOSE)
            .with_inner_size(LogicalSize::new(344.0, 88.0));
        let window = el.create_window(attrs).ok()?;
        let handle = window.window_handle().ok()?;
        let RawWindowHandle::AppKit(handle) = handle.as_raw() else {
            return None;
        };
        // SAFETY: winit guarantees this AppKit handle points to an NSView
        // for the borrowed window's lifetime. All view work is on main.
        let view = unsafe { handle.ns_view.cast::<NSView>().as_ref() };
        let native = view.window()?;
        // Foreplay editor SexOsDarkGlass card, text and muted colors.
        let color = |r: f64, g: f64, b: f64| {
            NSColor::colorWithSRGBRed_green_blue_alpha(r / 255.0, g / 255.0, b / 255.0, 1.0)
        };
        native.setBackgroundColor(Some(&color(24., 28., 40.)));
        let label = |y, font: Retained<NSFont>, color: Retained<NSColor>| {
            let field = NSTextField::labelWithString(&NSString::new(), main);
            field.setFrame(NSRect::new(NSPoint::new(76., y), NSSize::new(252., 22.)));
            field.setFont(Some(&font));
            field.setTextColor(Some(&color));
            view.addSubview(&field);
            field
        };
        let phase = label(
            44.,
            NSFont::systemFontOfSize_weight(15., 0.3),
            color(240., 243., 248.),
        );
        let elapsed = label(
            19.,
            NSFont::monospacedDigitSystemFontOfSize_weight(12., 0.),
            color(142., 155., 176.),
        );
        let spinner = NSProgressIndicator::initWithFrame(
            NSProgressIndicator::alloc(main),
            NSRect::new(NSPoint::new(24., 28.), NSSize::new(32., 32.)),
        );
        spinner.setStyle(NSProgressIndicatorStyle::Spinning);
        spinner.setIndeterminate(true);
        view.addSubview(&spinner);
        // SAFETY: AppKit permits a nil sender for these action methods.
        unsafe { spinner.startAnimation(None) };
        native.center();
        native.orderFront(None);
        Some(Self {
            _window: window,
            phase,
            elapsed,
            spinner,
        })
    }
}

impl Drop for Panel {
    fn drop(&mut self) {
        // SAFETY: stop the matching animation on main before window teardown.
        unsafe { self.spinner.stopAnimation(None) }
    }
}
