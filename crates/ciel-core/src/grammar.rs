//! Constrained-decoding grammars (GBNF) for JSON output modes.
//!
//! The server turns OpenAI `response_format` fields into a [`GrammarSpec`]
//! here; the engine applies it as a sampler mask, so the model can only emit
//! tokens that keep the output inside the grammar.

use crate::error::{CielError, Result};
use crate::types::GrammarSpec;

/// Standard JSON grammar (the one from the llama.cpp examples, MIT licensed).
/// Accepts any valid JSON document: object, array, string, number, literals.
const JSON_GBNF: &str = r#"root  ::= object | array
value ::= object | array | string | number | ( "true" ws ) | ( "false" ws ) | ( "null" ws )
object ::=
  "{" ws (
    string ws ":" ws value ("," ws string ws ":" ws value)*
  )? "}"
array ::=
  "[" ws (
    value ("," ws value)*
  )? "]"
string ::=
  "\"" (
    [^"\\\x00-\x1F] |
    "\\" (["\\/bfnrt] | "u" HEX HEX HEX HEX)
  )* "\""
number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
HEX ::= [0-9A-Fa-f]
ws ::= ([ \t\n]? )
"#;

/// Grammar for `response_format: {"type": "json_object"}` — any JSON value.
pub fn json_object_grammar() -> GrammarSpec {
    GrammarSpec {
        gbnf: JSON_GBNF.to_string(),
        root: "root".to_string(),
    }
}

/// Grammar for `response_format: {"type": "json_schema", "json_schema": {...}}`.
///
/// Converts the JSON schema via llama.cpp's `json_schema_to_grammar`.
/// Returns an error when the schema cannot be converted (invalid JSON or an
/// unsupported construct) — the server maps that to a 400 response.
pub fn json_schema_grammar(schema_json: &str) -> Result<GrammarSpec> {
    let gbnf = llama_cpp_2::json_schema_to_grammar(schema_json)
        .map_err(|e| CielError::Llama(format!("invalid JSON schema: {e}")))?;
    Ok(GrammarSpec {
        gbnf,
        root: "root".to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_object_grammar_is_well_formed() {
        let g = json_object_grammar();
        assert_eq!(g.root, "root");
        assert!(g.gbnf.contains("root  ::= object | array"));
        assert!(g.gbnf.contains("string ::="));
    }

    #[test]
    fn json_schema_grammar_converts_valid_schema() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
        });
        let g = json_schema_grammar(&schema.to_string()).expect("valid schema");
        assert!(!g.gbnf.is_empty());
        assert!(g.gbnf.contains("root"));
    }

    #[test]
    fn json_schema_grammar_rejects_invalid_schema() {
        // Not a JSON schema at all — llama.cpp's converter must reject it.
        let err = json_schema_grammar("this is not json").unwrap_err();
        assert!(err.to_string().contains("invalid JSON schema"), "{err}");
    }
}
