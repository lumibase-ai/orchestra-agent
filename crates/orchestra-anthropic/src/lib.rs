//! Anthropic Messages API adapter for the [`orchestra_agent::Provider`] port.
//!
//! Speaks the HTTP API directly (there is no official Rust SDK): one streaming
//! `POST /v1/messages` per model turn, decoded from Server-Sent Events.

mod accumulate;
mod request;
mod sse;

use std::fmt;
use std::time::Duration;

use async_trait::async_trait;
use futures_util::StreamExt;
use orchestra_agent::{Capabilities, ChatRequest, ChatStream, Provider, ProviderError};
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION, CONTENT_TYPE, RETRY_AFTER};
use serde_json::Value;

use crate::accumulate::Accumulator;
use crate::sse::SseDecoder;

pub(crate) const PROVIDER: &str = "anthropic";

pub const DEFAULT_BASE_URL: &str = "https://api.anthropic.com";
pub const API_VERSION: &str = "2026-10-21";
const FALLBACK_BETA: &str = "server-side-fallback-2026-07-01";

#[derive(Clone, PartialEq, Eq)]
pub enum Auth {
    /// Sent as `x-api-key`.
    ApiKey(String),
    /// An OAuth access token, sent as `Authorization: Bearer`.
    Bearer(String),
}

impl fmt::Debug for Auth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Auth::ApiKey(_) => "ApiKey(<redacted>)",
            Auth::Bearer(_) => "Bearer(<redacted>)",
        })
    }
}

#[derive(Debug, Clone)]
pub struct AnthropicConfig {
    pub auth: Auth,
    pub base_url: String,
    /// Values for the `anthropic-beta` header.
    pub betas: Vec<String>,
    /// Stream tool input as it is generated instead of after the API has buffered and validated
    /// each parameter. Turn it off behind a proxy or gateway that rejects the field.
    pub eager_input_streaming: bool,
    /// Let the API place a prompt-cache breakpoint on the last cacheable block of each request,
    /// so every turn of a run reads the turns before it from cache.
    pub automatic_caching: bool,
    /// When a safety classifier declines a request, have the API re-run it on the fallback model
    /// Anthropic recommends, inside the same call. Beta; not accepted by every model, and
    /// not available on Bedrock, Vertex AI or Foundry.
    pub refusal_fallbacks: bool,
    /// The longest silence tolerated on an open stream.
    pub read_timeout: Duration,
}

impl AnthropicConfig {
    pub fn new(api_key: impl Into<String>) -> Self {
        Self::with_auth(Auth::ApiKey(api_key.into()))
    }

    pub fn with_auth(auth: Auth) -> Self {
        Self {
            auth,
            base_url: DEFAULT_BASE_URL.to_owned(),
            betas: Vec::new(),
            eager_input_streaming: true,
            automatic_caching: true,
            refusal_fallbacks: false,
            read_timeout: Duration::from_secs(600),
        }
    }

    /// Reads `ANTHROPIC_API_KEY`, else `ANTHROPIC_AUTH_TOKEN`, and `ANTHROPIC_BASE_URL`.
    pub fn from_env() -> Result<Self, ProviderError> {
        let var = |name: &str| std::env::var(name).ok().filter(|value| !value.is_empty());
        let auth = var("ANTHROPIC_API_KEY")
            .map(Auth::ApiKey)
            .or_else(|| var("ANTHROPIC_AUTH_TOKEN").map(Auth::Bearer))
            .ok_or_else(|| {
                ProviderError::Config(
                    "no credentials: set ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN".to_owned(),
                )
            })?;
        let mut config = Self::with_auth(auth);
        if let Some(base_url) = var("ANTHROPIC_BASE_URL") {
            config.base_url = base_url;
        }
        Ok(config)
    }
}

pub struct AnthropicProvider {
    config: AnthropicConfig,
    http: reqwest::Client,
}

impl AnthropicProvider {
    pub fn new(config: AnthropicConfig) -> Result<Self, ProviderError> {
        // No overall timeout: a turn can legitimately stream for many minutes.
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(30))
            .read_timeout(config.read_timeout)
            .build()
            .map_err(|err| ProviderError::Config(format!("cannot build HTTP client: {err}")))?;
        Ok(Self { config, http })
    }

    pub fn from_env() -> Result<Self, ProviderError> {
        Self::new(AnthropicConfig::from_env()?)
    }

    fn headers(&self) -> Result<HeaderMap, ProviderError> {
        let value = |text: &str| {
            HeaderValue::from_str(text)
                .map_err(|_| ProviderError::Config("a header value has invalid characters".into()))
        };
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        headers.insert("anthropic-version", HeaderValue::from_static(API_VERSION));
        match &self.config.auth {
            Auth::ApiKey(key) => {
                let mut key = value(key)?;
                key.set_sensitive(true);
                headers.insert("x-api-key", key);
            }
            Auth::Bearer(token) => {
                let mut token = value(&format!("Bearer {token}"))?;
                token.set_sensitive(true);
                headers.insert(AUTHORIZATION, token);
            }
        }
        let mut betas = self.config.betas.clone();
        if self.config.refusal_fallbacks && !betas.iter().any(|beta| beta == FALLBACK_BETA) {
            betas.push(FALLBACK_BETA.to_owned());
        }
        if !betas.is_empty() {
            headers.insert("anthropic-beta", value(&betas.join(","))?);
        }
        Ok(headers)
    }
}

#[async_trait]
impl Provider for AnthropicProvider {
    fn name(&self) -> &str {
        PROVIDER
    }

    fn capabilities(&self, _model: &str) -> Capabilities {
        // True of every current Claude model. Token limits differ per model and are published by
        // the Models API (`GET /v1/models/{id}`), which this adapter does not query yet.
        Capabilities {
            tools: true,
            parallel_tool_calls: true,
            reasoning: true,
            prompt_caching: true,
            context_window: None,
            max_output_tokens: None,
        }
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChatStream, ProviderError> {
        let url = format!("{}/v1/messages", self.config.base_url.trim_end_matches('/'));
        let response = self
            .http
            .post(url)
            .headers(self.headers()?)
            .json(&request::build_body(&self.config, request))
            .send()
            .await
            .map_err(transport)?;
        if !response.status().is_success() {
            return Err(api_error(response).await);
        }

        let mut bytes = response.bytes_stream();
        let stream = async_stream::stream! {
            let mut decoder = SseDecoder::default();
            let mut accumulator = Accumulator::default();
            while let Some(chunk) = bytes.next().await {
                let chunk = match chunk {
                    Ok(chunk) => chunk,
                    Err(err) => {
                        yield Err(transport(err));
                        return;
                    }
                };
                for event in decoder.feed(&chunk) {
                    match accumulator.on_event(&event) {
                        Ok(events) => {
                            for event in events {
                                yield Ok(event);
                            }
                        }
                        Err(err) => {
                            yield Err(err);
                            return;
                        }
                    }
                    if accumulator.is_done() {
                        return;
                    }
                }
            }
            yield Err(ProviderError::Transport(
                "the connection closed before the message was complete".to_owned(),
            ));
        };
        Ok(Box::pin(stream))
    }
}

fn transport(err: reqwest::Error) -> ProviderError {
    // `without_url`: the URL adds nothing and a base URL can carry credentials.
    ProviderError::Transport(err.without_url().to_string())
}

async fn api_error(response: reqwest::Response) -> ProviderError {
    let status = response.status().as_u16();
    let header = |name: &str| {
        response
            .headers()
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned)
    };
    let retry_after = header(RETRY_AFTER.as_str())
        .and_then(|seconds| seconds.trim().parse::<f64>().ok())
        .filter(|seconds| seconds.is_finite() && *seconds >= 0.0)
        .map(Duration::from_secs_f64);
    let request_id = header("request-id");
    let text = response.text().await.unwrap_or_default();
    let body: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    let field = |key: &str| body["error"][key].as_str().map(str::to_owned);
    ProviderError::Api {
        status,
        kind: field("type").unwrap_or_else(|| "unknown".to_owned()),
        // A proxy in front of the API may answer with something that is not the API's JSON.
        message: field("message").unwrap_or_else(|| text.chars().take(500).collect()),
        request_id: request_id.or_else(|| body["request_id"].as_str().map(str::to_owned)),
        retry_after,
    }
}
