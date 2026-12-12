//! Assembling a streamed Messages API response.

use std::collections::BTreeMap;

use orchestra_agent::{
    ChatResponse, ContentBlock, Message, ProviderError, Role, StopReason, StreamEvent, Usage,
};
use serde_json::{json, Value};

use crate::sse::SseEvent;
use crate::PROVIDER;

enum Block {
    Text(String),
    ToolUse {
        id: String,
        name: String,
        json: String,
    },
    /// Any other block type. Kept as the JSON the API sent, with its deltas applied, so it can
    /// be sent back unchanged.
    Raw {
        value: Value,
        json: String,
    },
}

/// Folds stream events into the final message, yielding deltas on the way.
#[derive(Default)]
pub(crate) struct Accumulator {
    model: String,
    usage: Usage,
    stop_reason: Option<String>,
    blocks: BTreeMap<u64, Block>,
    done: bool,
}

impl Accumulator {
    pub fn is_done(&self) -> bool {
        self.done
    }

    pub fn on_event(&mut self, event: &SseEvent) -> Result<Vec<StreamEvent>, ProviderError> {
        let data: Value = serde_json::from_str(&event.data).map_err(|err| {
            ProviderError::Protocol(format!("event `{}` is not JSON: {err}", event.event))
        })?;
        let index = data["index"].as_u64().unwrap_or(0);
        let mut out = Vec::new();
        // Event types this adapter does not know (and `ping`) are skipped: the API adds new ones.
        match data["type"].as_str().unwrap_or(&event.event) {
            "message_start" => {
                let message = &data["message"];
                self.model = message["model"].as_str().unwrap_or_default().to_owned();
                self.read_usage(&message["usage"]);
            }
            "content_block_start" => self.start_block(index, &data["content_block"]),
            "content_block_delta" => {
                let delta = &data["delta"];
                let text = |key: &str| delta[key].as_str().unwrap_or_default();
                match (
                    delta["type"].as_str().unwrap_or_default(),
                    self.blocks.get_mut(&index),
                ) {
                    ("text_delta", Some(Block::Text(buffer))) => {
                        buffer.push_str(text("text"));
                        out.push(StreamEvent::TextDelta(text("text").to_owned()));
                    }
                    (
                        "input_json_delta",
                        Some(Block::ToolUse { json, .. } | Block::Raw { json, .. }),
                    ) => {
                        json.push_str(text("partial_json"));
                    }
                    ("thinking_delta", Some(Block::Raw { value, .. })) => {
                        append(value, "thinking", text("thinking"));
                        out.push(StreamEvent::ThinkingDelta(text("thinking").to_owned()));
                    }
                    ("signature_delta", Some(Block::Raw { value, .. })) => {
                        append(value, "signature", text("signature"));
                    }
                    ("text_delta", Some(Block::Raw { value, .. })) => {
                        append(value, "text", text("text"));
                    }
                    _ => {}
                }
            }
            "content_block_stop" => {
                if let Some(Block::Raw { value, json }) = self.blocks.get_mut(&index) {
                    // Server-side tool calls stream their input the way client tools do.
                    if let Ok(input) = serde_json::from_str::<Value>(json) {
                        value["input"] = input;
                    }
                }
            }
            "message_delta" => {
                if let Some(reason) = data["delta"]["stop_reason"].as_str() {
                    self.stop_reason = Some(reason.to_owned());
                }
                self.read_usage(&data["usage"]);
            }
            "message_stop" => {
                self.done = true;
                out.push(StreamEvent::Done(Box::new(self.finish())));
            }
            "error" => {
                let error = &data["error"];
                return Err(ProviderError::Stream {
                    kind: error["type"].as_str().unwrap_or("unknown").to_owned(),
                    message: error["message"].as_str().unwrap_or_default().to_owned(),
                });
            }
            _ => {}
        }
        Ok(out)
    }

    fn start_block(&mut self, index: u64, block: &Value) {
        let field = |key: &str| block[key].as_str().unwrap_or_default().to_owned();
        let state = match block["type"].as_str().unwrap_or_default() {
            "text" => Block::Text(field("text")),
            "tool_use" => Block::ToolUse {
                id: field("id"),
                name: field("name"),
                json: String::new(),
            },
            kind => {
                if kind == "fallback" {
                    // Another model takes over from here and continues from the text so far.
                    // The API wants the reasoning and tool calls of the declined attempt left
                    // out when the turn is sent back, and those tool calls must not run.
                    self.blocks.retain(|_, earlier| match earlier {
                        Block::Text(_) => true,
                        Block::Raw { value, .. } => value["type"] == "fallback",
                        Block::ToolUse { .. } => false,
                    });
                }
                Block::Raw {
                    value: block.clone(),
                    json: String::new(),
                }
            }
        };
        self.blocks.insert(index, state);
    }

    /// Later events repeat the counts they know, so each field present replaces the stored one.
    fn read_usage(&mut self, usage: &Value) {
        let read = |key: &str, slot: &mut u64| {
            if let Some(count) = usage[key].as_u64() {
                *slot = count;
            }
        };
        read("input_tokens", &mut self.usage.input_tokens);
        read("output_tokens", &mut self.usage.output_tokens);
        read(
            "cache_read_input_tokens",
            &mut self.usage.cache_read_input_tokens,
        );
        read(
            "cache_creation_input_tokens",
            &mut self.usage.cache_creation_input_tokens,
        );
    }

    fn finish(&mut self) -> ChatResponse {
        let content = std::mem::take(&mut self.blocks)
            .into_values()
            .filter_map(|block| match block {
                Block::Text(text) if text.is_empty() => None,
                Block::Text(text) => Some(ContentBlock::Text { text }),
                Block::ToolUse { id, name, json } => Some(tool_use(id, name, json)),
                Block::Raw { value, .. } => Some(ContentBlock::Opaque {
                    provider: PROVIDER.to_owned(),
                    data: value,
                }),
            })
            .collect();
        let stop_reason = match self.stop_reason.as_deref() {
            Some("end_turn") => StopReason::EndTurn,
            Some("tool_use") => StopReason::ToolUse,
            Some("max_tokens") => StopReason::MaxTokens,
            Some("stop_sequence") => StopReason::StopSequence,
            Some("pause_turn") => StopReason::PauseTurn,
            Some("refusal") => StopReason::Refusal,
            Some(other) => StopReason::Other(other.to_owned()),
            None => StopReason::Other("missing".to_owned()),
        };
        ChatResponse {
            message: Message {
                role: Role::Assistant,
                content,
            },
            stop_reason,
            usage: self.usage,
            model: std::mem::take(&mut self.model),
        }
    }
}

/// The API does not validate eagerly streamed tool input, so it is parsed strictly here. Input
/// that is not a JSON object (invalid, or cut off at `max_tokens`) is kept as raw text for the
/// agent loop to report back to the model.
fn tool_use(id: String, name: String, json: String) -> ContentBlock {
    let parsed = if json.trim().is_empty() {
        Ok(json!({}))
    } else {
        serde_json::from_str::<Value>(&json)
    };
    let (input, invalid_input) = match parsed {
        Ok(input) if input.is_object() => (input, None),
        _ => (json!({}), Some(json)),
    };
    ContentBlock::ToolUse {
        id,
        name,
        input,
        invalid_input,
    }
}

fn append(value: &mut Value, key: &str, text: &str) {
    let mut joined = value[key].as_str().unwrap_or_default().to_owned();
    joined.push_str(text);
    value[key] = Value::String(joined);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(events: &[Value]) -> (Vec<StreamEvent>, ChatResponse) {
        let mut accumulator = Accumulator::default();
        let mut out = Vec::new();
        for data in events {
            let event = SseEvent {
                event: data["type"].as_str().unwrap().to_owned(),
                data: data.to_string(),
            };
            out.extend(accumulator.on_event(&event).unwrap());
        }
        assert!(accumulator.is_done());
        match out.pop() {
            Some(StreamEvent::Done(response)) => (out, *response),
            other => panic!("expected Done last, got {other:?}"),
        }
    }

    fn start(index: u64, block: Value) -> Value {
        json!({ "type": "content_block_start", "index": index, "content_block": block })
    }

    fn delta(index: u64, delta: Value) -> Value {
        json!({ "type": "content_block_delta", "index": index, "delta": delta })
    }

    fn stop(index: u64) -> Value {
        json!({ "type": "content_block_stop", "index": index })
    }

    fn message_start() -> Value {
        json!({ "type": "message_start", "message": {
            "id": "msg_1", "model": "claude-opus-5-5",
            "usage": { "input_tokens": 100, "cache_read_input_tokens": 40, "output_tokens": 1 },
        } })
    }

    fn message_end(stop_reason: &str) -> [Value; 2] {
        [
            json!({ "type": "message_delta", "delta": { "stop_reason": stop_reason }, "usage": { "output_tokens": 30 } }),
            json!({ "type": "message_stop" }),
        ]
    }

    #[test]
    fn assembles_thinking_text_and_tool_calls() {
        let mut events = vec![
            message_start(),
            json!({ "type": "ping" }),
            start(
                0,
                json!({ "type": "thinking", "thinking": "", "signature": "" }),
            ),
            delta(0, json!({ "type": "thinking_delta", "thinking": "Add " })),
            delta(0, json!({ "type": "thinking_delta", "thinking": "them." })),
            delta(0, json!({ "type": "signature_delta", "signature": "c2ln" })),
            stop(0),
            start(1, json!({ "type": "text", "text": "" })),
            delta(1, json!({ "type": "text_delta", "text": "Let me " })),
            delta(1, json!({ "type": "text_delta", "text": "check." })),
            stop(1),
            start(
                2,
                json!({ "type": "tool_use", "id": "toolu_1", "name": "add", "input": {} }),
            ),
            delta(
                2,
                json!({ "type": "input_json_delta", "partial_json": "{\"a\": 2, " }),
            ),
            delta(
                2,
                json!({ "type": "input_json_delta", "partial_json": "\"b\": 3}" }),
            ),
            stop(2),
            start(
                3,
                json!({ "type": "tool_use", "id": "toolu_2", "name": "now", "input": {} }),
            ),
            stop(3),
            json!({ "type": "some_future_event", "anything": true }),
        ];
        events.extend(message_end("tool_use"));

        let (deltas, response) = run(&events);

        assert_eq!(
            deltas,
            vec![
                StreamEvent::ThinkingDelta("Add ".to_owned()),
                StreamEvent::ThinkingDelta("them.".to_owned()),
                StreamEvent::TextDelta("Let me ".to_owned()),
                StreamEvent::TextDelta("check.".to_owned()),
            ]
        );
        assert_eq!(response.stop_reason, StopReason::ToolUse);
        assert_eq!(response.model, "claude-opus-5-5");
        assert_eq!(
            response.usage,
            Usage {
                input_tokens: 100,
                output_tokens: 30,
                cache_read_input_tokens: 40,
                cache_creation_input_tokens: 0,
            }
        );
        assert_eq!(
            response.message.content,
            vec![
                ContentBlock::Opaque {
                    provider: "anthropic".to_owned(),
                    data: json!({ "type": "thinking", "thinking": "Add them.", "signature": "c2ln" }),
                },
                ContentBlock::Text {
                    text: "Let me check.".to_owned()
                },
                ContentBlock::ToolUse {
                    id: "toolu_1".to_owned(),
                    name: "add".to_owned(),
                    input: json!({ "a": 2, "b": 3 }),
                    invalid_input: None,
                },
                ContentBlock::ToolUse {
                    id: "toolu_2".to_owned(),
                    name: "now".to_owned(),
                    input: json!({}),
                    invalid_input: None,
                },
            ]
        );
    }

    #[test]
    fn keeps_unparseable_tool_input_as_raw_text() {
        let mut events = vec![
            message_start(),
            start(
                0,
                json!({ "type": "tool_use", "id": "toolu_1", "name": "write", "input": {} }),
            ),
            delta(
                0,
                json!({ "type": "input_json_delta", "partial_json": "{\"path\": \"a.txt\", \"conte" }),
            ),
            stop(0),
        ];
        events.extend(message_end("max_tokens"));

        let (_, response) = run(&events);

        assert_eq!(response.stop_reason, StopReason::MaxTokens);
        assert_eq!(
            response.message.content,
            vec![ContentBlock::ToolUse {
                id: "toolu_1".to_owned(),
                name: "write".to_owned(),
                input: json!({}),
                invalid_input: Some("{\"path\": \"a.txt\", \"conte".to_owned()),
            }]
        );
    }

    #[test]
    fn a_fallback_drops_the_declined_attempts_reasoning_and_tool_calls() {
        let fallback = json!({ "type": "fallback", "from": { "model": "claude-opus-5-5" }, "to": { "model": "claude-opus-4-8" } });
        let mut events = vec![
            message_start(),
            start(
                0,
                json!({ "type": "thinking", "thinking": "", "signature": "a" }),
            ),
            stop(0),
            start(1, json!({ "type": "text", "text": "Part one. " })),
            stop(1),
            start(
                2,
                json!({ "type": "tool_use", "id": "toolu_1", "name": "add", "input": {} }),
            ),
            stop(2),
            start(3, fallback.clone()),
            stop(3),
            start(4, json!({ "type": "text", "text": "Part two." })),
            stop(4),
        ];
        events.extend(message_end("end_turn"));

        let (_, response) = run(&events);

        assert_eq!(
            response.message.content,
            vec![
                ContentBlock::Text {
                    text: "Part one. ".to_owned()
                },
                ContentBlock::Opaque {
                    provider: "anthropic".to_owned(),
                    data: fallback,
                },
                ContentBlock::Text {
                    text: "Part two.".to_owned()
                },
            ]
        );
    }

    #[test]
    fn reports_an_error_event() {
        let mut accumulator = Accumulator::default();
        let event = SseEvent {
            event: "error".to_owned(),
            data: json!({ "type": "error", "error": { "type": "overloaded_error", "message": "Overloaded" } })
                .to_string(),
        };
        assert_eq!(
            accumulator.on_event(&event).unwrap_err(),
            ProviderError::Stream {
                kind: "overloaded_error".to_owned(),
                message: "Overloaded".to_owned(),
            }
        );
    }
}
