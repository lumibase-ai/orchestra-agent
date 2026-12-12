//! Tools the model may call.

use std::future::Future;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// What the model is told about a tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    /// Say when to call the tool, not only what it does: models decide from this text.
    pub description: String,
    /// JSON Schema of the input object.
    pub input_schema: Value,
}

/// A failed tool call. The message goes back to the model as an error result.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct ToolError(pub String);

impl ToolError {
    pub fn new(message: impl std::fmt::Display) -> Self {
        Self(message.to_string())
    }
}

impl From<String> for ToolError {
    fn from(message: String) -> Self {
        Self(message)
    }
}

impl From<&str> for ToolError {
    fn from(message: &str) -> Self {
        Self(message.to_owned())
    }
}

impl From<serde_json::Error> for ToolError {
    fn from(err: serde_json::Error) -> Self {
        Self(format!("invalid input: {err}"))
    }
}

#[async_trait]
pub trait Tool: Send + Sync {
    fn spec(&self) -> ToolSpec;

    /// `input` is a JSON object that has every property the schema lists as required. Anything
    /// stricter (types, ranges) is for the tool to check, typically by deserializing `input`.
    async fn call(&self, input: Value) -> Result<String, ToolError>;
}

/// A tool made from an async closure.
pub struct FnTool<F> {
    spec: ToolSpec,
    f: F,
}

impl<F, Fut> FnTool<F>
where
    F: Fn(Value) -> Fut + Send + Sync,
    Fut: Future<Output = Result<String, ToolError>> + Send,
{
    pub fn new(spec: ToolSpec, f: F) -> Self {
        Self { spec, f }
    }
}

#[async_trait]
impl<F, Fut> Tool for FnTool<F>
where
    F: Fn(Value) -> Fut + Send + Sync,
    Fut: Future<Output = Result<String, ToolError>> + Send,
{
    fn spec(&self) -> ToolSpec {
        self.spec.clone()
    }

    async fn call(&self, input: Value) -> Result<String, ToolError> {
        (self.f)(input).await
    }
}

/// The tools of one agent, in registration order. The order is part of the request prefix, so
/// keep it stable between turns for prompt caching.
#[derive(Clone, Default)]
pub struct ToolRegistry {
    tools: Vec<(ToolSpec, Arc<dyn Tool>)>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a tool. A tool with the same name is replaced in place.
    pub fn register(&mut self, tool: impl Tool + 'static) -> &mut Self {
        let spec = tool.spec();
        let entry = (spec, Arc::new(tool) as Arc<dyn Tool>);
        match self.tools.iter().position(|(s, _)| s.name == entry.0.name) {
            Some(i) => self.tools[i] = entry,
            None => self.tools.push(entry),
        }
        self
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    pub fn specs(&self) -> Vec<ToolSpec> {
        self.tools.iter().map(|(spec, _)| spec.clone()).collect()
    }

    pub(crate) fn get(&self, name: &str) -> Option<(&ToolSpec, &Arc<dyn Tool>)> {
        self.tools
            .iter()
            .find(|(spec, _)| spec.name == name)
            .map(|(spec, tool)| (spec, tool))
    }
}

/// The checks the loop makes before running a tool: the input is an object and has the
/// properties the schema requires. This is not full JSON Schema validation.
pub(crate) fn check_input(spec: &ToolSpec, input: &Value) -> Result<(), String> {
    let Some(object) = input.as_object() else {
        return Err("input must be a JSON object".to_owned());
    };
    let required = spec
        .input_schema
        .get("required")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    let missing: Vec<&str> = required
        .iter()
        .filter_map(Value::as_str)
        .filter(|key| !object.contains_key(*key))
        .collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "missing required properties: {}",
            missing.join(", ")
        ))
    }
}
