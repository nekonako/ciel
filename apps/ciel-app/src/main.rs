//! Ciel app entry point.
//!
//! The UI in [`app::App`] is renderer-agnostic: which window system backs it
//! is selected purely by cargo features on this crate.
//!
//! * default build (`desktop` feature) -> webview window via dioxus-desktop
//! * `--no-default-features --features native` -> Dioxus Native (Blitz) window
//! * `--no-default-features --features web` -> browser bundle via `dx serve --platform web`

mod api;
mod app;
mod pages;
mod store;
mod styles;

fn main() {
    dioxus::launch(app::App);
}
