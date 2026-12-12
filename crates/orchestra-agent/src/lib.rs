//! Provider-neutral agent runtime.
//!
//! The crate has four parts and no HTTP dependency:
//!
//! - [`message`]: one message format every provider adapter maps to and from.
//! - [`provider`]: the [`Provider`] port. An adapter turns a [`ChatRequest`] into a stream of
//!   [`StreamEvent`]s that ends with the assembled [`ChatResponse`].
//! - [`tool`]: tool declarations ([`ToolSpec`]) and implementations ([`Tool`]).
//! - [`agent`]: the loop. Call the model, run the tools it asks for, send the results back, repeat.
//!
//! Scope: this is the runtime a worker uses to run a model-backed agent. It does not dispatch,
//! lease, persist or authorize anything; those stay with the Orchestra service and its ports.

pub mod agent;
pub mod message;
pub mod provider;
pub mod tool;

pub use agent::{
    Agent, AgentConfig, AgentError, AgentEvent, EventSink, FinishReason, NoopSink, RunOutcome,
};
pub use message::{ContentBlock, Message, Role};
pub use provider::{
    Capabilities, ChatRequest, ChatResponse, ChatStream, Effort, Provider, ProviderError,
    StopReason, StreamEvent, Usage,
};
pub use tokio_util::sync::CancellationToken;
pub use tool::{FnTool, Tool, ToolError, ToolRegistry, ToolSpec};
