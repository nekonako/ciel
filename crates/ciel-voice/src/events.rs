//! Events emitted by the voice pipeline (also the WebSocket protocol).

use serde::Serialize;

/// Pipeline phase, surfaced to UIs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// Mic muted / pipeline paused.
    Paused,
    /// Listening for the wake word.
    Idle,
    /// Wake word heard; next utterance is a command.
    Active,
    /// Generating an LLM answer.
    Thinking,
    /// Speaking the answer.
    Speaking,
}

impl std::fmt::Display for Phase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Phase::Paused => "paused",
            Phase::Idle => "idle",
            Phase::Active => "active",
            Phase::Thinking => "thinking",
            Phase::Speaking => "speaking",
        };
        f.write_str(s)
    }
}

/// Anything a subscriber (WebSocket client, CLI, UI) may want to see.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum VoiceEvent {
    State {
        phase: Phase,
    },
    /// A transcribed user utterance. `is_final` distinguishes partials (future).
    Transcript {
        text: String,
        is_final: bool,
    },
    /// A chunk of the assistant answer (streamed while speaking).
    Assistant {
        text: String,
    },
    Error {
        message: String,
    },
}

/// Commands accepted by the pipeline (WebSocket / CLI control channel).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum Command {
    Status,
    Pause,
    Resume,
    /// Speak this text directly (skips the LLM).
    Say {
        text: String,
    },
    Quit,
}
