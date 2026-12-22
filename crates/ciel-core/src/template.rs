//! Fallback chat templates.
//!
//! The engine prefers the chat template baked into the GGUF file
//! (`LlamaModel::chat_template` + `apply_chat_template`), which covers Qwen,
//! Llama-3, Mistral, Gemma, etc. automatically. These hand-rolled fallbacks
//! are only used when the model has no template metadata (e.g. raw/base
//! models or unusual exports).

use crate::types::{ChatMessage, Role};

/// ChatML, used by Qwen and many community fine-tunes.
pub fn fallback_chatml(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for m in messages {
        out.push_str(&format!(
            "<|im_start|>{}\n{}<|im_end|>\n",
            m.role.as_str(),
            m.content
        ));
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

/// Llama-3 style template.
pub fn fallback_llama3(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for m in messages {
        out.push_str(&format!(
            "<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>",
            m.role.as_str(),
            m.content
        ));
    }
    out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    out
}

/// Gemma style template.
pub fn fallback_gemma(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for m in messages {
        let role = if m.role == Role::Assistant {
            "model"
        } else {
            "user"
        };
        out.push_str(&format!(
            "<start_of_turn>{}\n{}<end_of_turn>\n",
            role, m.content
        ));
    }
    out.push_str("<start_of_turn>model\n");
    out
}

/// No template at all — messages are concatenated (for base/instruct-agnostic use).
pub fn fallback_raw(messages: &[ChatMessage]) -> String {
    messages
        .iter()
        .map(|m| m.content.clone())
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chatml_renders_and_ends_with_assistant_tag() {
        let msgs = vec![
            ChatMessage {
                role: Role::System,
                content: "be nice".into(),
            },
            ChatMessage {
                role: Role::User,
                content: "hi".into(),
            },
        ];
        let out = fallback_chatml(&msgs);
        assert!(out.contains("<|im_start|>system\nbe nice<|im_end|>"));
        assert!(out.ends_with("<|im_start|>assistant\n"));
    }
}
