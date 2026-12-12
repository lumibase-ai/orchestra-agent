//! The agent loop against a scripted provider: no network, deterministic.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use futures_util::stream;
use orchestra_agent::{
    Agent, AgentConfig, AgentEvent, CancellationToken, Capabilities, ChatRequest, ChatResponse,
    ChatStream, ContentBlock, FinishReason, FnTool, Message, NoopSink, Provider, ProviderError,
    Role, StopReason, StreamEvent, ToolError, ToolRegistry, ToolSpec, Usage,
};
use serde_json::{json, Value};

/// Answers each `stream` call with the next scripted turn and records what it was sent.
struct Scripted {
    turns: Mutex<VecDeque<Result<Vec<StreamEvent>, ProviderError>>>,
    requests: Mutex<Vec<ChatRequest>>,
}

impl Scripted {
    fn new(turns: Vec<Result<Vec<StreamEvent>, ProviderError>>) -> Arc<Self> {
        Arc::new(Self {
            turns: Mutex::new(turns.into()),
            requests: Mutex::new(Vec::new()),
        })
    }

    fn requests(&self) -> Vec<ChatRequest> {
        self.requests.lock().unwrap().clone()
    }
}

#[async_trait]
impl Provider for Scripted {
    fn name(&self) -> &str {
        "scripted"
    }

    fn capabilities(&self, _model: &str) -> Capabilities {
        Capabilities::default()
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChatStream, ProviderError> {
        self.requests.lock().unwrap().push(request.clone());
        let turn = self
            .turns
            .lock()
            .unwrap()
            .pop_front()
            .expect("the script ran out of turns");
        Ok(Box::pin(stream::iter(turn?.into_iter().map(Ok))))
    }
}

fn turn(content: Vec<ContentBlock>, stop_reason: StopReason) -> Vec<StreamEvent> {
    let mut events: Vec<StreamEvent> = content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text } => Some(StreamEvent::TextDelta(text.clone())),
            _ => None,
        })
        .collect();
    events.push(StreamEvent::Done(Box::new(ChatResponse {
        message: Message {
            role: Role::Assistant,
            content,
        },
        stop_reason,
        usage: Usage {
            input_tokens: 10,
            output_tokens: 5,
            ..Usage::default()
        },
        model: "scripted-1".to_owned(),
    })));
    events
}

fn text(text: &str) -> ContentBlock {
    ContentBlock::Text {
        text: text.to_owned(),
    }
}

fn tool_use(id: &str, name: &str, input: Value) -> ContentBlock {
    ContentBlock::ToolUse {
        id: id.to_owned(),
        name: name.to_owned(),
        input,
        invalid_input: None,
    }
}

fn add_tool(
) -> FnTool<impl Fn(Value) -> std::future::Ready<Result<String, ToolError>> + Send + Sync> {
    FnTool::new(
        ToolSpec {
            name: "add".to_owned(),
            description: "Add two integers.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": { "a": { "type": "integer" }, "b": { "type": "integer" } },
                "required": ["a", "b"],
            }),
        },
        |input: Value| {
            let sum = input["a"]
                .as_i64()
                .zip(input["b"].as_i64())
                .map(|(a, b)| a + b);
            std::future::ready(
                sum.map(|s| s.to_string())
                    .ok_or_else(|| "a and b must be integers".into()),
            )
        },
    )
}

fn agent(provider: Arc<Scripted>, config: AgentConfig) -> Agent {
    let mut tools = ToolRegistry::new();
    tools.register(add_tool());
    Agent::new(provider, tools, config)
}

fn results_of(message: &Message) -> Vec<(&str, &str, bool)> {
    message
        .content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::ToolResult {
                tool_use_id,
                content,
                is_error,
            } => Some((tool_use_id.as_str(), content.as_str(), *is_error)),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn runs_tools_and_feeds_results_back() {
    let provider = Scripted::new(vec![
        Ok(turn(
            vec![
                text("Let me add those."),
                tool_use("t1", "add", json!({ "a": 2, "b": 3 })),
                tool_use("t2", "add", json!({ "a": 10, "b": 20 })),
            ],
            StopReason::ToolUse,
        )),
        Ok(turn(vec![text("5 and 30.")], StopReason::EndTurn)),
    ]);
    let events = Mutex::new(Vec::new());
    let sink = |event: AgentEvent| events.lock().unwrap().push(event);

    let outcome = agent(provider.clone(), AgentConfig::new("scripted-1"))
        .run(
            vec![Message::user("2+3 and 10+20?")],
            &sink,
            &CancellationToken::new(),
        )
        .await
        .unwrap();

    assert_eq!(outcome.finish, FinishReason::EndTurn);
    assert_eq!(outcome.final_text, "5 and 30.");
    assert_eq!(outcome.steps, 2);
    assert_eq!(outcome.usage.input_tokens, 20);
    assert_eq!(outcome.usage.output_tokens, 10);

    // user, assistant (tool calls), user (results), assistant (answer)
    assert_eq!(outcome.messages.len(), 4);
    assert_eq!(
        results_of(&outcome.messages[2]),
        vec![("t1", "5", false), ("t2", "30", false)],
        "both results travel in one user message, in call order"
    );

    // The second request carried the whole conversation so far, and the tool list.
    let requests = provider.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[1].messages, outcome.messages[..3]);
    assert_eq!(requests[1].tools[0].name, "add");

    let events = events.into_inner().unwrap();
    assert_eq!(events.first(), Some(&AgentEvent::StepStarted { step: 1 }));
    assert_eq!(
        events.last(),
        Some(&AgentEvent::Finished {
            reason: FinishReason::EndTurn
        })
    );
    assert!(events.contains(&AgentEvent::TextDelta {
        text: "5 and 30.".to_owned()
    }));
    assert!(events.contains(&AgentEvent::ToolCallFinished {
        id: "t1".to_owned(),
        name: "add".to_owned(),
        content: "5".to_owned(),
        is_error: false,
    }));
}

#[tokio::test]
async fn bad_tool_calls_become_error_results() {
    let provider = Scripted::new(vec![
        Ok(turn(
            vec![
                tool_use("t1", "nope", json!({})),
                tool_use("t2", "add", json!({ "a": 1 })),
                tool_use("t3", "add", json!({ "a": "x", "b": 1 })),
                ContentBlock::ToolUse {
                    id: "t4".to_owned(),
                    name: "add".to_owned(),
                    input: json!({}),
                    invalid_input: Some("{\"a\": 1, \"b".to_owned()),
                },
            ],
            StopReason::ToolUse,
        )),
        Ok(turn(vec![text("Sorry.")], StopReason::EndTurn)),
    ]);

    let outcome = agent(provider, AgentConfig::new("scripted-1"))
        .run(
            vec![Message::user("go")],
            &NoopSink,
            &CancellationToken::new(),
        )
        .await
        .unwrap();

    assert_eq!(
        results_of(&outcome.messages[2]),
        vec![
            ("t1", "unknown tool: nope", true),
            ("t2", "missing required properties: b", true),
            ("t3", "a and b must be integers", true),
            ("t4", r#"{"INVALID_JSON":"{\"a\": 1, \"b"}"#, true),
        ]
    );
    assert_eq!(outcome.finish, FinishReason::EndTurn);
}

#[tokio::test]
async fn stops_at_max_steps_with_a_resumable_conversation() {
    let call = || {
        Ok(turn(
            vec![tool_use("t", "add", json!({ "a": 1, "b": 1 }))],
            StopReason::ToolUse,
        ))
    };
    let provider = Scripted::new(vec![call(), call(), call()]);
    let mut config = AgentConfig::new("scripted-1");
    config.max_steps = 2;

    let outcome = agent(provider.clone(), config)
        .run(
            vec![Message::user("loop")],
            &NoopSink,
            &CancellationToken::new(),
        )
        .await
        .unwrap();

    assert_eq!(outcome.finish, FinishReason::MaxSteps);
    assert_eq!(outcome.steps, 2);
    assert_eq!(provider.requests().len(), 2);
    assert_eq!(outcome.messages.last().unwrap().role, Role::User);
    assert_eq!(results_of(outcome.messages.last().unwrap()).len(), 1);
}

#[tokio::test]
async fn truncated_turn_does_not_run_its_tools() {
    let provider = Scripted::new(vec![Ok(turn(
        vec![text("Working"), tool_use("t1", "add", json!({ "a": 1 }))],
        StopReason::MaxTokens,
    ))]);

    let outcome = agent(provider, AgentConfig::new("scripted-1"))
        .run(
            vec![Message::user("go")],
            &NoopSink,
            &CancellationToken::new(),
        )
        .await
        .unwrap();

    assert_eq!(outcome.finish, FinishReason::MaxTokens);
    assert_eq!(
        results_of(outcome.messages.last().unwrap()),
        vec![("t1", "not run: the turn ended early", true)],
        "the cut-off call is answered so the conversation can be sent again"
    );
}

#[tokio::test]
async fn refused_turn_is_left_out_of_the_conversation() {
    let provider = Scripted::new(vec![Ok(turn(
        vec![text("Here is how")],
        StopReason::Refusal,
    ))]);
    let input = vec![Message::user("go")];

    let outcome = agent(provider, AgentConfig::new("scripted-1"))
        .run(input.clone(), &NoopSink, &CancellationToken::new())
        .await
        .unwrap();

    assert_eq!(outcome.finish, FinishReason::Refusal);
    assert_eq!(outcome.messages, input);
    assert_eq!(outcome.final_text, "");
}

fn overloaded() -> ProviderError {
    ProviderError::Api {
        status: 529,
        kind: "overloaded_error".to_owned(),
        message: "Overloaded".to_owned(),
        request_id: None,
        retry_after: None,
    }
}

#[tokio::test(start_paused = true)]
async fn retries_retryable_errors_before_output() {
    let provider = Scripted::new(vec![
        Err(overloaded()),
        Err(ProviderError::Transport("connection reset".to_owned())),
        Ok(turn(vec![text("ok")], StopReason::EndTurn)),
    ]);
    let events = Mutex::new(Vec::new());
    let sink = |event: AgentEvent| events.lock().unwrap().push(event);

    let outcome = agent(provider.clone(), AgentConfig::new("scripted-1"))
        .run(vec![Message::user("go")], &sink, &CancellationToken::new())
        .await
        .unwrap();

    assert_eq!(outcome.final_text, "ok");
    assert_eq!(outcome.steps, 1, "retries are not steps");
    assert_eq!(provider.requests().len(), 3);
    let delays: Vec<u64> = events
        .into_inner()
        .unwrap()
        .into_iter()
        .filter_map(|event| match event {
            AgentEvent::Retrying { delay_ms, .. } => Some(delay_ms),
            _ => None,
        })
        .collect();
    assert_eq!(delays, vec![500, 1000]);
}

#[tokio::test(start_paused = true)]
async fn gives_back_the_conversation_when_the_provider_fails() {
    let bad_request = ProviderError::Api {
        status: 400,
        kind: "invalid_request_error".to_owned(),
        message: "nope".to_owned(),
        request_id: Some("req_1".to_owned()),
        retry_after: None,
    };
    let provider = Scripted::new(vec![
        Ok(turn(
            vec![tool_use("t1", "add", json!({ "a": 1, "b": 2 }))],
            StopReason::ToolUse,
        )),
        Err(bad_request.clone()),
    ]);

    let err = agent(provider.clone(), AgentConfig::new("scripted-1"))
        .run(
            vec![Message::user("go")],
            &NoopSink,
            &CancellationToken::new(),
        )
        .await
        .unwrap_err();

    assert_eq!(*err.source, bad_request);
    assert_eq!(err.step, 2);
    assert_eq!(provider.requests().len(), 2, "a 400 is not retried");
    assert_eq!(err.messages.len(), 3);
    assert_eq!(results_of(&err.messages[2]), vec![("t1", "3", false)]);
    assert_eq!(err.usage.output_tokens, 5);
}

#[tokio::test(start_paused = true)]
async fn cancel_during_a_tool_answers_every_call() {
    let provider = Scripted::new(vec![Ok(turn(
        vec![tool_use("t1", "sleep", json!({}))],
        StopReason::ToolUse,
    ))]);
    let mut tools = ToolRegistry::new();
    tools.register(FnTool::new(
        ToolSpec {
            name: "sleep".to_owned(),
            description: "Sleep for an hour.".to_owned(),
            input_schema: json!({ "type": "object", "properties": {} }),
        },
        |_input: Value| async {
            tokio::time::sleep(Duration::from_secs(3600)).await;
            Ok("done".to_owned())
        },
    ));
    let agent = Agent::new(provider, tools, AgentConfig::new("scripted-1"));
    let cancel = CancellationToken::new();
    let canceller = cancel.clone();
    let sink = move |event: AgentEvent| {
        if matches!(event, AgentEvent::ToolCallStarted { .. }) {
            canceller.cancel();
        }
    };

    let outcome = agent
        .run(vec![Message::user("go")], &sink, &cancel)
        .await
        .unwrap();

    assert_eq!(outcome.finish, FinishReason::Cancelled);
    assert_eq!(
        results_of(outcome.messages.last().unwrap()),
        vec![("t1", "cancelled", true)]
    );
}

#[tokio::test]
async fn cancelled_before_start_makes_no_request() {
    let provider = Scripted::new(vec![]);
    let cancel = CancellationToken::new();
    cancel.cancel();

    let outcome = agent(provider.clone(), AgentConfig::new("scripted-1"))
        .run(vec![Message::user("go")], &NoopSink, &cancel)
        .await
        .unwrap();

    assert_eq!(outcome.finish, FinishReason::Cancelled);
    assert_eq!(outcome.steps, 0);
    assert!(provider.requests().is_empty());
}
