//! The provider port: what the agent loop needs from a model API.

use std::pin::Pin;
use std::time::Duration;

use async_trait::async_trait;
use futures_util::Stream;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::message::Message;
use crate::tool::ToolSpec;

/// What a model can do. Adapters report it per model; `None` means "not known", not "unlimited".
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Capabilities {
    pub tools: bool,
    pub parallel_tool_calls: bool,
    pub reasoning: bool,
    pub prompt_caching: bool,
    pub context_window: Option<u32>,
    pub max_output_tokens: Option<u32>,
}

/// How hard the model should think, for providers that expose such a control.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Effort {
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl Effort {
    pub fn as_str(self) -> &'static str {
        match self {
            Effort::Low => "low",
            Effort::Medium => "medium",
            Effort::High => "high",
            Effort::Xhigh => "xhigh",
            Effort::Max => "max",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChatRequest {
    pub model: String,
    pub system: Option<String>,
    pub messages: Vec<Message>,
    pub tools: Vec<ToolSpec>,
    pub max_tokens: u32,
    pub effort: Option<Effort>,
    /// Provider-specific request fields, merged into the request body by the adapter. This is the
    /// escape hatch for features the neutral request does not model.
    pub provider_options: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    EndTurn,
    ToolUse,
    MaxTokens,
    StopSequence,
    /// A server-side tool loop paused; send the conversation again to resume it.
    PauseTurn,
    /// The provider declined the request. Any partial output must be discarded.
    Refusal,
    Other(String),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_input_tokens: u64,
    pub cache_creation_input_tokens: u64,
}

impl std::ops::AddAssign for Usage {
    fn add_assign(&mut self, other: Self) {
        self.input_tokens += other.input_tokens;
        self.output_tokens += other.output_tokens;
        self.cache_read_input_tokens += other.cache_read_input_tokens;
        self.cache_creation_input_tokens += other.cache_creation_input_tokens;
    }
}

/// One complete model turn.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatResponse {
    /// The assistant message, ready to append to the conversation as it is.
    pub message: Message,
    pub stop_reason: StopReason,
    pub usage: Usage,
    /// The model that produced the message; may differ from the one requested.
    pub model: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    TextDelta(String),
    /// Reasoning the provider chose to show. May never arrive even when the model reasons.
    ThinkingDelta(String),
    /// Always the last event of a successful stream.
    Done(Box<ChatResponse>),
}

pub type ChatStream = Pin<Box<dyn Stream<Item = Result<StreamEvent, ProviderError>> + Send>>;

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ProviderError {
    /// The provider answered with an HTTP error status.
    #[error("API error {status} ({kind}): {message}")]
    Api {
        status: u16,
        /// The provider's error type, e.g. `rate_limit_error`.
        kind: String,
        message: String,
        request_id: Option<String>,
        retry_after: Option<Duration>,
    },
    /// The provider reported an error after the stream had started.
    #[error("stream error ({kind}): {message}")]
    Stream { kind: String, message: String },
    #[error("transport error: {0}")]
    Transport(String),
    /// The provider sent something the adapter cannot interpret.
    #[error("protocol error: {0}")]
    Protocol(String),
    #[error("configuration error: {0}")]
    Config(String),
}

impl ProviderError {
    /// Whether sending the same request again can succeed.
    pub fn is_retryable(&self) -> bool {
        match self {
            ProviderError::Api { status, .. } => {
                matches!(status, 408 | 409 | 429) || *status >= 500
            }
            ProviderError::Transport(_) => true,
            _ => false,
        }
    }

    pub fn retry_after(&self) -> Option<Duration> {
        match self {
            ProviderError::Api { retry_after, .. } => *retry_after,
            _ => None,
        }
    }
}

#[async_trait]
pub trait Provider: Send + Sync {
    /// A stable identifier, also used to tag [`crate::ContentBlock::Opaque`] blocks.
    fn name(&self) -> &str;

    fn capabilities(&self, model: &str) -> Capabilities;

    /// Start one model turn. Errors returned here happened before any output, so the caller may
    /// retry them; errors inside the stream happened after output may have been shown.
    async fn stream(&self, request: &ChatRequest) -> Result<ChatStream, ProviderError>;
}
