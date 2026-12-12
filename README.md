# orchestra-agent

A small, provider-neutral agent runtime in Rust: call the model, run the tools it asks for, send
the results back, repeat.

| Crate | Purpose |
| --- | --- |
| `orchestra-agent` | Message format shared by every provider, the `Provider` port, tools, and the agent loop. No HTTP dependency. |
| `orchestra-anthropic` | Anthropic Messages API adapter for that port: streaming over SSE, tool use. |

Status: early. The API will change.

## What the loop does

- Stops at a step limit, on cancellation, or when the model finishes.
- Retries retryable provider errors that happen before any output.
- Runs the tool calls of one turn concurrently and answers every call, including calls that were
  invalid, unknown, cut off at `max_tokens`, or cancelled.
- Always returns a conversation that can be sent to the provider again, also when the run fails.

Not included yet: tool approval, a cost budget, session persistence, MCP, multi-agent.

## Use

```toml
[dependencies]
orchestra-agent = { git = "https://github.com/lumibase-ai/orchestra-agent" }
orchestra-anthropic = { git = "https://github.com/lumibase-ai/orchestra-agent" }
```

```rust
use std::sync::Arc;
use orchestra_agent::{Agent, AgentConfig, CancellationToken, Message, NoopSink, ToolRegistry};
use orchestra_anthropic::AnthropicProvider;

let provider = AnthropicProvider::from_env()?; // ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN
let agent = Agent::new(Arc::new(provider), ToolRegistry::new(), AgentConfig::new("claude-opus-5-5"));
let outcome = agent
    .run(vec![Message::user("Hello")], &NoopSink, &CancellationToken::new())
    .await?;
println!("{}", outcome.final_text);
```

Pass an `EventSink` instead of `NoopSink` to receive text deltas, tool calls and retries as they
happen. `crates/orchestra-anthropic/examples/chat.rs` is a complete program with a tool.

A new model provider is one crate implementing `orchestra_agent::Provider`.

## Develop

```sh
cargo test --workspace   # offline: a scripted provider and a local HTTP server
cargo run -p orchestra-anthropic --example chat -- "your prompt"   # live; needs an API key
```

## License

Apache-2.0
