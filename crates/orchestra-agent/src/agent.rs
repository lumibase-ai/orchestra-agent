//! The agent loop.
//!
//! One run is: send the conversation to the model, append its answer, run the tools it asked
//! for, append their results, and repeat until the model stops asking. The loop keeps one
//! invariant: the conversation it returns can always be sent to the provider again, whether
//! the run ended normally, hit a limit, was cancelled or failed.

use std::sync::Arc;
use std::time::Duration;

use futures_util::future::join_all;
use futures_util::StreamExt;
use serde::Serialize;
use serde_json::{json, Map, Value};
use tokio_util::sync::CancellationToken;

use crate::message::{ContentBlock, Message, Role};
use crate::provider::{
    ChatRequest, ChatResponse, Effort, Provider, ProviderError, StopReason, StreamEvent, Usage,
};
use crate::tool::{check_input, ToolRegistry};

const MAX_RETRY_DELAY: Duration = Duration::from_secs(30);

#[derive(Debug, Clone)]
pub struct AgentConfig {
    pub model: String,
    pub system: Option<String>,
    /// Output cap for one model turn.
    pub max_tokens: u32,
    /// Model turns allowed in one run.
    pub max_steps: u32,
    pub effort: Option<Effort>,
    /// Passed through to the provider adapter; see [`ChatRequest::provider_options`].
    pub provider_options: Map<String, Value>,
    /// Retries per model turn, for retryable errors that happen before any output.
    pub max_retries: u32,
    /// First retry delay; doubles each attempt. A provider's `retry-after` takes precedence.
    pub retry_base_delay: Duration,
}

impl AgentConfig {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            system: None,
            max_tokens: 64_000,
            max_steps: 25,
            effort: None,
            provider_options: Map::new(),
            max_retries: 2,
            retry_base_delay: Duration::from_millis(500),
        }
    }
}

/// Progress of a run, for the host application to render.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    StepStarted {
        step: u32,
    },
    TextDelta {
        text: String,
    },
    ThinkingDelta {
        text: String,
    },
    /// A model turn completed. Text streamed during a step that never reports this (retry,
    /// refusal, cancel, error) is not part of the conversation and should be discarded.
    StepFinished {
        step: u32,
        stop_reason: StopReason,
        usage: Usage,
    },
    ToolCallStarted {
        id: String,
        name: String,
        input: Value,
    },
    ToolCallFinished {
        id: String,
        name: String,
        content: String,
        is_error: bool,
    },
    Retrying {
        attempt: u32,
        delay_ms: u64,
        error: String,
    },
    Finished {
        reason: FinishReason,
    },
}

/// Receives [`AgentEvent`]s. Called from the task that drives the run, so keep it quick.
pub trait EventSink: Send + Sync {
    fn emit(&self, event: AgentEvent);
}

impl<F: Fn(AgentEvent) + Send + Sync> EventSink for F {
    fn emit(&self, event: AgentEvent) {
        self(event)
    }
}

pub struct NoopSink;

impl EventSink for NoopSink {
    fn emit(&self, _event: AgentEvent) {}
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// The model finished its answer.
    EndTurn,
    /// `max_steps` model turns were used; the model may not be done.
    MaxSteps,
    /// The last turn was cut off at `max_tokens`. Tool calls in it were not run.
    MaxTokens,
    /// The provider declined. The declined turn is not in the conversation.
    Refusal,
    Cancelled,
    /// The provider stopped for a reason this crate does not know.
    Other(String),
}

#[derive(Debug, Clone)]
pub struct RunOutcome {
    /// The input conversation plus everything the run added.
    pub messages: Vec<Message>,
    /// Text of the last assistant message.
    pub final_text: String,
    pub finish: FinishReason,
    /// Summed over every model turn of the run.
    pub usage: Usage,
    pub steps: u32,
}

/// A run that stopped on a provider error. `messages` holds the conversation up to the failed
/// turn, so the caller can resume from it.
#[derive(Debug, thiserror::Error)]
#[error("agent run failed at step {step}: {source}")]
pub struct AgentError {
    pub step: u32,
    /// Boxed to keep the error, and so every `Result` that carries it, small.
    #[source]
    pub source: Box<ProviderError>,
    pub messages: Vec<Message>,
    pub usage: Usage,
}

pub struct Agent {
    provider: Arc<dyn Provider>,
    tools: ToolRegistry,
    config: AgentConfig,
}

impl Agent {
    pub fn new(provider: Arc<dyn Provider>, tools: ToolRegistry, config: AgentConfig) -> Self {
        Self {
            provider,
            tools,
            config,
        }
    }

    pub fn config(&self) -> &AgentConfig {
        &self.config
    }

    /// Run until the model stops asking for tools, a limit is reached or `cancel` fires.
    ///
    /// `messages` must end with a user message. Dropping the returned future also stops the
    /// run, but only `cancel` gives back the conversation.
    pub async fn run(
        &self,
        messages: Vec<Message>,
        sink: &dyn EventSink,
        cancel: &CancellationToken,
    ) -> Result<RunOutcome, AgentError> {
        let mut request = ChatRequest {
            model: self.config.model.clone(),
            system: self.config.system.clone(),
            messages,
            tools: self.tools.specs(),
            max_tokens: self.config.max_tokens,
            effort: self.config.effort,
            provider_options: self.config.provider_options.clone(),
        };
        let mut usage = Usage::default();
        let mut step = 0;

        let finish = loop {
            if cancel.is_cancelled() {
                break FinishReason::Cancelled;
            }
            if step >= self.config.max_steps {
                break FinishReason::MaxSteps;
            }
            step += 1;
            sink.emit(AgentEvent::StepStarted { step });

            let response = match self.model_turn(&request, sink, cancel).await {
                Ok(Some(response)) => response,
                Ok(None) => break FinishReason::Cancelled,
                Err(source) => {
                    return Err(AgentError {
                        step,
                        source: Box::new(source),
                        messages: request.messages,
                        usage,
                    })
                }
            };
            usage += response.usage;
            if response.stop_reason == StopReason::Refusal {
                break FinishReason::Refusal;
            }
            sink.emit(AgentEvent::StepFinished {
                step,
                stop_reason: response.stop_reason.clone(),
                usage: response.usage,
            });

            let assistant = response.message;
            if assistant.content.is_empty() {
                // Nothing to append; an empty assistant message cannot be sent back.
                match response.stop_reason {
                    StopReason::PauseTurn => continue,
                    other => break finish_reason(other),
                }
            }
            request.messages.push(assistant);
            let assistant = request.messages.last().expect("just pushed");

            match response.stop_reason {
                StopReason::ToolUse => {
                    let (results, cancelled) = self.run_tools(assistant, sink, cancel).await;
                    if results.is_empty() {
                        break FinishReason::Other("tool_use without a tool call".to_owned());
                    }
                    request.messages.push(Message {
                        role: Role::User,
                        content: results,
                    });
                    if cancelled {
                        break FinishReason::Cancelled;
                    }
                }
                StopReason::PauseTurn => {}
                other => {
                    // A turn that ends any other way can still hold tool calls (cut off at
                    // max_tokens, for one). They are not run, but each needs an answer.
                    let unanswered = skipped_results(assistant, "not run: the turn ended early");
                    if !unanswered.is_empty() {
                        request.messages.push(Message {
                            role: Role::User,
                            content: unanswered,
                        });
                    }
                    break finish_reason(other);
                }
            }
        };

        sink.emit(AgentEvent::Finished {
            reason: finish.clone(),
        });
        let final_text = request
            .messages
            .iter()
            .rev()
            .find(|m| m.role == Role::Assistant)
            .map(Message::text)
            .unwrap_or_default();
        Ok(RunOutcome {
            messages: request.messages,
            final_text,
            finish,
            usage,
            steps: step,
        })
    }

    /// One model turn. `Ok(None)` means the run was cancelled; whatever had streamed is dropped.
    async fn model_turn(
        &self,
        request: &ChatRequest,
        sink: &dyn EventSink,
        cancel: &CancellationToken,
    ) -> Result<Option<ChatResponse>, ProviderError> {
        let mut attempt = 0;
        let mut stream = loop {
            let started = tokio::select! {
                biased;
                _ = cancel.cancelled() => return Ok(None),
                started = self.provider.stream(request) => started,
            };
            match started {
                Ok(stream) => break stream,
                Err(err) if err.is_retryable() && attempt < self.config.max_retries => {
                    attempt += 1;
                    let delay = err
                        .retry_after()
                        .unwrap_or_else(|| backoff(self.config.retry_base_delay, attempt))
                        .min(MAX_RETRY_DELAY);
                    sink.emit(AgentEvent::Retrying {
                        attempt,
                        delay_ms: delay.as_millis() as u64,
                        error: err.to_string(),
                    });
                    tokio::select! {
                        biased;
                        _ = cancel.cancelled() => return Ok(None),
                        _ = tokio::time::sleep(delay) => {}
                    }
                }
                Err(err) => return Err(err),
            }
        };

        loop {
            let item = tokio::select! {
                biased;
                _ = cancel.cancelled() => return Ok(None),
                item = stream.next() => item,
            };
            match item {
                Some(Ok(StreamEvent::TextDelta(text))) => sink.emit(AgentEvent::TextDelta { text }),
                Some(Ok(StreamEvent::ThinkingDelta(text))) => {
                    sink.emit(AgentEvent::ThinkingDelta { text })
                }
                Some(Ok(StreamEvent::Done(response))) => return Ok(Some(*response)),
                Some(Err(err)) => return Err(err),
                None => {
                    return Err(ProviderError::Protocol(
                        "stream ended without a final message".to_owned(),
                    ))
                }
            }
        }
    }

    /// Run every tool call of `assistant` concurrently and return one result per call, in call
    /// order. On cancel the calls in flight are dropped and every call is answered as cancelled.
    async fn run_tools(
        &self,
        assistant: &Message,
        sink: &dyn EventSink,
        cancel: &CancellationToken,
    ) -> (Vec<ContentBlock>, bool) {
        let calls = assistant.content.iter().filter_map(|block| match block {
            ContentBlock::ToolUse {
                id,
                name,
                input,
                invalid_input,
            } => Some(self.run_tool(id, name, input, invalid_input.as_deref(), sink)),
            _ => None,
        });
        tokio::select! {
            biased;
            _ = cancel.cancelled() => (skipped_results(assistant, "cancelled"), true),
            results = join_all(calls) => (results, false),
        }
    }

    async fn run_tool(
        &self,
        id: &str,
        name: &str,
        input: &Value,
        invalid_input: Option<&str>,
        sink: &dyn EventSink,
    ) -> ContentBlock {
        sink.emit(AgentEvent::ToolCallStarted {
            id: id.to_owned(),
            name: name.to_owned(),
            input: input.clone(),
        });
        let outcome = match (invalid_input, self.tools.get(name)) {
            (Some(raw), _) => Err(json!({ "INVALID_JSON": raw }).to_string()),
            (None, None) => Err(format!("unknown tool: {name}")),
            (None, Some((spec, tool))) => match check_input(spec, input) {
                Ok(()) => tool.call(input.clone()).await.map_err(|err| err.0),
                Err(problem) => Err(problem),
            },
        };
        let (content, is_error) = match outcome {
            Ok(content) => (content, false),
            Err(message) => (message, true),
        };
        sink.emit(AgentEvent::ToolCallFinished {
            id: id.to_owned(),
            name: name.to_owned(),
            content: content.clone(),
            is_error,
        });
        ContentBlock::ToolResult {
            tool_use_id: id.to_owned(),
            content,
            is_error,
        }
    }
}

fn finish_reason(stop: StopReason) -> FinishReason {
    match stop {
        StopReason::EndTurn | StopReason::StopSequence => FinishReason::EndTurn,
        StopReason::MaxTokens => FinishReason::MaxTokens,
        StopReason::Refusal => FinishReason::Refusal,
        StopReason::ToolUse => FinishReason::Other("tool_use".to_owned()),
        StopReason::PauseTurn => FinishReason::Other("pause_turn".to_owned()),
        StopReason::Other(reason) => FinishReason::Other(reason),
    }
}

/// An error result for every tool call of `assistant`, for calls that are not going to run.
fn skipped_results(assistant: &Message, why: &str) -> Vec<ContentBlock> {
    assistant
        .content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::ToolUse { id, .. } => Some(ContentBlock::ToolResult {
                tool_use_id: id.clone(),
                content: why.to_owned(),
                is_error: true,
            }),
            _ => None,
        })
        .collect()
}

fn backoff(base: Duration, attempt: u32) -> Duration {
    base.saturating_mul(2u32.saturating_pow(attempt.saturating_sub(1)))
}
