//! The adapter over real HTTP, against a local server that plays back a canned response.

use std::sync::Arc;
use std::time::Duration;

use futures_util::StreamExt;
use orchestra_agent::{
    Agent, AgentConfig, CancellationToken, ChatRequest, FinishReason, FnTool, Message, NoopSink,
    Provider, ProviderError, StopReason, StreamEvent, ToolRegistry, ToolSpec,
};
use orchestra_anthropic::{AnthropicConfig, AnthropicProvider, Auth};
use serde_json::{json, Map, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Serves one canned response per connection, in order, and returns each request it received
/// as (head, JSON body).
async fn serve(responses: Vec<String>) -> (String, tokio::task::JoinHandle<Vec<(String, Value)>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let mut requests = Vec::new();
        for response in responses {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut received = Vec::new();
            let (head, body) = loop {
                let mut chunk = [0u8; 4096];
                let n = socket.read(&mut chunk).await.unwrap();
                assert!(n > 0, "the client closed before sending a full request");
                received.extend_from_slice(&chunk[..n]);
                let Some(end) = received.windows(4).position(|w| w == b"\r\n\r\n") else {
                    continue;
                };
                let head = String::from_utf8_lossy(&received[..end]).to_lowercase();
                let length: usize = head
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length:"))
                    .map(|value| value.trim().parse().unwrap())
                    .unwrap_or(0);
                if received.len() >= end + 4 + length {
                    let body =
                        serde_json::from_slice(&received[end + 4..end + 4 + length]).unwrap();
                    break (head, body);
                }
            };
            requests.push((head, body));
            socket.write_all(response.as_bytes()).await.unwrap();
            socket.shutdown().await.unwrap();
        }
        requests
    });
    (base_url, server)
}

fn sse(events: &[Value]) -> String {
    let mut response =
        "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n"
            .to_owned();
    for event in events {
        let name = event["type"].as_str().unwrap();
        response.push_str(&format!("event: {name}\ndata: {event}\n\n"));
    }
    response
}

fn message_start() -> Value {
    json!({ "type": "message_start", "message": { "id": "msg_1", "model": "claude-opus-5-5", "usage": { "input_tokens": 12, "output_tokens": 1 } } })
}

fn message_end(stop_reason: &str, output_tokens: u64) -> [Value; 2] {
    [
        json!({ "type": "message_delta", "delta": { "stop_reason": stop_reason }, "usage": { "output_tokens": output_tokens } }),
        json!({ "type": "message_stop" }),
    ]
}

fn text_turn(text: &str) -> String {
    let mut events = vec![
        message_start(),
        json!({ "type": "content_block_start", "index": 0, "content_block": { "type": "text", "text": "" } }),
        json!({ "type": "content_block_delta", "index": 0, "delta": { "type": "text_delta", "text": text } }),
        json!({ "type": "content_block_stop", "index": 0 }),
    ];
    events.extend(message_end("end_turn", 7));
    sse(&events)
}

fn tool_turn() -> String {
    let mut events = vec![
        message_start(),
        json!({ "type": "content_block_start", "index": 0, "content_block": { "type": "thinking", "thinking": "", "signature": "" } }),
        json!({ "type": "content_block_delta", "index": 0, "delta": { "type": "signature_delta", "signature": "c2ln" } }),
        json!({ "type": "content_block_stop", "index": 0 }),
        json!({ "type": "content_block_start", "index": 1, "content_block": { "type": "tool_use", "id": "toolu_1", "name": "add", "input": {} } }),
        json!({ "type": "content_block_delta", "index": 1, "delta": { "type": "input_json_delta", "partial_json": "{\"a\": 2," } }),
        json!({ "type": "content_block_delta", "index": 1, "delta": { "type": "input_json_delta", "partial_json": " \"b\": 3}" } }),
        json!({ "type": "content_block_stop", "index": 1 }),
    ];
    events.extend(message_end("tool_use", 20));
    sse(&events)
}

fn provider(base_url: String, auth: Auth) -> AnthropicProvider {
    let mut config = AnthropicConfig::with_auth(auth);
    config.base_url = base_url;
    AnthropicProvider::new(config).unwrap()
}

fn request() -> ChatRequest {
    ChatRequest {
        model: "claude-opus-5-5".to_owned(),
        system: None,
        messages: vec![Message::user("Xin chào")],
        tools: Vec::new(),
        max_tokens: 1024,
        effort: None,
        provider_options: Map::new(),
    }
}

#[tokio::test]
async fn streams_a_turn_and_sends_the_expected_request() {
    let (base_url, server) = serve(vec![text_turn("Chào bạn!")]).await;
    let provider = provider(base_url, Auth::ApiKey("test-key".to_owned()));

    let events: Vec<_> = provider.stream(&request()).await.unwrap().collect().await;

    assert_eq!(events.len(), 2);
    assert_eq!(
        events[0],
        Ok(StreamEvent::TextDelta("Chào bạn!".to_owned()))
    );
    let Ok(StreamEvent::Done(response)) = &events[1] else {
        panic!("expected Done, got {:?}", events[1]);
    };
    assert_eq!(response.message.text(), "Chào bạn!");
    assert_eq!(response.stop_reason, StopReason::EndTurn);
    assert_eq!(
        (response.usage.input_tokens, response.usage.output_tokens),
        (12, 7)
    );

    let (head, body) = server.await.unwrap().remove(0);
    assert!(head.starts_with("post /v1/messages "), "{head}");
    assert!(head.contains("x-api-key: test-key"), "{head}");
    assert!(head.contains("anthropic-version: 2026-10-21"), "{head}");
    assert!(!head.contains("anthropic-beta"), "{head}");
    assert_eq!(body["stream"], true);
    assert_eq!(body["messages"][0]["content"][0]["text"], "Xin chào");
}

#[tokio::test]
async fn agent_loop_round_trips_a_tool_call() {
    let (base_url, server) = serve(vec![tool_turn(), text_turn("2 + 3 = 5")]).await;
    let provider = provider(base_url, Auth::Bearer("test-token".to_owned()));
    let mut tools = ToolRegistry::new();
    tools.register(FnTool::new(
        ToolSpec {
            name: "add".to_owned(),
            description: "Add two integers.".to_owned(),
            input_schema: json!({ "type": "object", "required": ["a", "b"] }),
        },
        |input: Value| async move {
            Ok((input["a"].as_i64().unwrap() + input["b"].as_i64().unwrap()).to_string())
        },
    ));
    let agent = Agent::new(
        Arc::new(provider),
        tools,
        AgentConfig::new("claude-opus-5-5"),
    );

    let outcome = agent
        .run(
            vec![Message::user("2+3?")],
            &NoopSink,
            &CancellationToken::new(),
        )
        .await
        .unwrap();

    assert_eq!(outcome.finish, FinishReason::EndTurn);
    assert_eq!(outcome.final_text, "2 + 3 = 5");
    assert_eq!(outcome.usage.output_tokens, 27);

    let requests = server.await.unwrap();
    let (head, second) = &requests[1];
    assert!(head.contains("authorization: bearer test-token"), "{head}");
    assert_eq!(
        second["messages"][1]["content"],
        json!([
            { "type": "thinking", "thinking": "", "signature": "c2ln" },
            { "type": "tool_use", "id": "toolu_1", "name": "add", "input": { "a": 2, "b": 3 } },
        ]),
        "the assistant turn goes back unchanged, reasoning block included"
    );
    assert_eq!(
        second["messages"][2]["content"],
        json!([{ "type": "tool_result", "tool_use_id": "toolu_1", "content": "5" }])
    );
    assert_eq!(second["tools"][0]["name"], "add");
}

#[tokio::test]
async fn maps_an_http_error() {
    let body = json!({ "type": "error", "error": { "type": "rate_limit_error", "message": "Slow down" }, "request_id": "req_body" }).to_string();
    let response = format!(
        "HTTP/1.1 429 Too Many Requests\r\ncontent-type: application/json\r\nretry-after: 7\r\nrequest-id: req_header\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    );
    let (base_url, _server) = serve(vec![response]).await;
    let provider = provider(base_url, Auth::ApiKey("test-key".to_owned()));

    let err = provider.stream(&request()).await.err().unwrap();

    assert_eq!(
        err,
        ProviderError::Api {
            status: 429,
            kind: "rate_limit_error".to_owned(),
            message: "Slow down".to_owned(),
            request_id: Some("req_header".to_owned()),
            retry_after: Some(Duration::from_secs(7)),
        }
    );
    assert!(err.is_retryable());
}

#[tokio::test]
async fn a_stream_cut_short_is_a_transport_error() {
    let cut = sse(&[
        message_start(),
        json!({ "type": "content_block_start", "index": 0, "content_block": { "type": "text", "text": "" } }),
        json!({ "type": "content_block_delta", "index": 0, "delta": { "type": "text_delta", "text": "Half" } }),
    ]);
    let (base_url, _server) = serve(vec![cut]).await;
    let provider = provider(base_url, Auth::ApiKey("test-key".to_owned()));

    let events: Vec<_> = provider.stream(&request()).await.unwrap().collect().await;

    assert_eq!(events[0], Ok(StreamEvent::TextDelta("Half".to_owned())));
    assert!(
        matches!(events.last(), Some(Err(ProviderError::Transport(_)))),
        "{events:?}"
    );
    assert!(!events.iter().any(|e| matches!(e, Ok(StreamEvent::Done(_)))));
}
