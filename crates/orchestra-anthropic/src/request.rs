//! Building the Messages API request body from the neutral request.

use orchestra_agent::{ChatRequest, ContentBlock, Message, Role};
use serde_json::{json, Map, Value};

use crate::{AnthropicConfig, PROVIDER};

pub(crate) fn build_body(config: &AnthropicConfig, request: &ChatRequest) -> Value {
    let mut body = Map::new();
    body.insert("model".into(), json!(request.model));
    body.insert("max_tokens".into(), json!(request.max_tokens));
    body.insert("stream".into(), json!(true));
    if let Some(system) = request.system.as_deref().filter(|s| !s.is_empty()) {
        body.insert("system".into(), json!(system));
    }
    let messages: Vec<Value> = request.messages.iter().filter_map(message).collect();
    body.insert("messages".into(), Value::Array(messages));
    if !request.tools.is_empty() {
        let tools = request.tools.iter().map(|tool| {
            let mut spec = json!({
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
            });
            if config.eager_input_streaming {
                spec["eager_input_streaming"] = json!(true);
            }
            spec
        });
        body.insert("tools".into(), Value::Array(tools.collect()));
    }
    if let Some(effort) = request.effort {
        body.insert("output_config".into(), json!({ "effort": effort.as_str() }));
    }
    if config.automatic_caching {
        body.insert("cache_control".into(), json!({ "type": "ephemeral" }));
    }
    if config.refusal_fallbacks {
        body.insert("fallbacks".into(), json!("default"));
    }
    for (key, value) in &request.provider_options {
        merge(body.entry(key.clone()).or_insert(Value::Null), value);
    }
    Value::Object(body)
}

/// `None` when nothing in the message can be sent: the API rejects empty content.
fn message(message: &Message) -> Option<Value> {
    let content: Vec<Value> = message.content.iter().filter_map(block).collect();
    if content.is_empty() {
        return None;
    }
    let role = match message.role {
        Role::User => "user",
        Role::Assistant => "assistant",
    };
    Some(json!({ "role": role, "content": content }))
}

fn block(block: &ContentBlock) -> Option<Value> {
    match block {
        ContentBlock::Text { text } if text.is_empty() => None,
        ContentBlock::Text { text } => Some(json!({ "type": "text", "text": text })),
        ContentBlock::ToolUse {
            id, name, input, ..
        } => Some(json!({ "type": "tool_use", "id": id, "name": name, "input": input })),
        ContentBlock::ToolResult {
            tool_use_id,
            content,
            is_error,
        } => {
            let mut result =
                json!({ "type": "tool_result", "tool_use_id": tool_use_id, "content": content });
            if *is_error {
                result["is_error"] = json!(true);
            }
            Some(result)
        }
        // Sent back exactly as received. Blocks of another provider mean nothing here.
        ContentBlock::Opaque { provider, data } => (provider == PROVIDER).then(|| data.clone()),
    }
}

/// Objects merge key by key, so an option such as `output_config.task_budget` adds to what the
/// adapter set instead of replacing it. Anything else overwrites.
fn merge(target: &mut Value, source: &Value) {
    match (target, source) {
        (Value::Object(target), Value::Object(source)) => {
            for (key, value) in source {
                merge(target.entry(key.clone()).or_insert(Value::Null), value);
            }
        }
        (target, source) => *target = source.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use orchestra_agent::{Effort, ToolSpec};

    fn request() -> ChatRequest {
        ChatRequest {
            model: "claude-opus-5-5".to_owned(),
            system: Some("Be brief.".to_owned()),
            messages: vec![
                Message::user("What is 2+3?"),
                Message {
                    role: Role::Assistant,
                    content: vec![
                        ContentBlock::Opaque {
                            provider: "anthropic".to_owned(),
                            data: json!({ "type": "thinking", "thinking": "", "signature": "sig" }),
                        },
                        ContentBlock::Opaque {
                            provider: "other".to_owned(),
                            data: json!({ "type": "reasoning" }),
                        },
                        ContentBlock::Text {
                            text: String::new(),
                        },
                        ContentBlock::ToolUse {
                            id: "toolu_1".to_owned(),
                            name: "add".to_owned(),
                            input: json!({ "a": 2, "b": 3 }),
                            invalid_input: None,
                        },
                    ],
                },
                Message {
                    role: Role::User,
                    content: vec![
                        ContentBlock::ToolResult {
                            tool_use_id: "toolu_1".to_owned(),
                            content: "5".to_owned(),
                            is_error: false,
                        },
                        ContentBlock::ToolResult {
                            tool_use_id: "toolu_2".to_owned(),
                            content: "boom".to_owned(),
                            is_error: true,
                        },
                    ],
                },
                Message::assistant(""),
            ],
            tools: vec![ToolSpec {
                name: "add".to_owned(),
                description: "Add two integers.".to_owned(),
                input_schema: json!({ "type": "object" }),
            }],
            max_tokens: 64_000,
            effort: Some(Effort::Medium),
            provider_options: Map::new(),
        }
    }

    #[test]
    fn maps_the_neutral_request() {
        let body = build_body(&AnthropicConfig::new("k"), &request());
        assert_eq!(
            body,
            json!({
                "model": "claude-opus-5-5",
                "max_tokens": 64_000,
                "stream": true,
                "system": "Be brief.",
                "messages": [
                    { "role": "user", "content": [{ "type": "text", "text": "What is 2+3?" }] },
                    { "role": "assistant", "content": [
                        { "type": "thinking", "thinking": "", "signature": "sig" },
                        { "type": "tool_use", "id": "toolu_1", "name": "add", "input": { "a": 2, "b": 3 } },
                    ] },
                    { "role": "user", "content": [
                        { "type": "tool_result", "tool_use_id": "toolu_1", "content": "5" },
                        { "type": "tool_result", "tool_use_id": "toolu_2", "content": "boom", "is_error": true },
                    ] },
                ],
                "tools": [{
                    "name": "add",
                    "description": "Add two integers.",
                    "input_schema": { "type": "object" },
                    "eager_input_streaming": true,
                }],
                "output_config": { "effort": "medium" },
                "cache_control": { "type": "ephemeral" },
            })
        );
    }

    #[test]
    fn switches_and_provider_options_shape_the_body() {
        let mut config = AnthropicConfig::new("k");
        config.eager_input_streaming = false;
        config.automatic_caching = false;
        config.refusal_fallbacks = true;
        let mut request = request();
        request.provider_options = json!({
            "output_config": { "task_budget": { "type": "tokens", "total": 64_000 } },
            "thinking": { "type": "adaptive", "display": "summarized" },
            "max_tokens": 1024,
        })
        .as_object()
        .unwrap()
        .clone();

        let body = build_body(&config, &request);

        assert_eq!(body["tools"][0].get("eager_input_streaming"), None);
        assert_eq!(body.get("cache_control"), None);
        assert_eq!(body["fallbacks"], "default");
        assert_eq!(
            body["output_config"],
            json!({ "effort": "medium", "task_budget": { "type": "tokens", "total": 64_000 } })
        );
        assert_eq!(body["thinking"]["display"], "summarized");
        assert_eq!(body["max_tokens"], 1024);
    }
}
