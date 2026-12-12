//! One agent run against the live API, streaming to the terminal.
//!
//! ```sh
//! export ANTHROPIC_API_KEY=...   # or ANTHROPIC_AUTH_TOKEN
//! cargo run -p orchestra-anthropic --example chat -- "How many words are in 'to be or not to be'?"
//! ```
//!
//! `ORCHESTRA_MODEL` picks another model. Ctrl-C cancels the run.

use std::io::Write;
use std::sync::Arc;

use orchestra_agent::{
    Agent, AgentConfig, AgentEvent, CancellationToken, Effort, FnTool, Message, ToolRegistry,
    ToolSpec,
};
use orchestra_anthropic::{AnthropicConfig, AnthropicProvider};
use serde_json::{json, Value};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let prompt = std::env::args().skip(1).collect::<Vec<_>>().join(" ");
    let prompt = if prompt.is_empty() {
        "How many words are in 'to be or not to be'? Use the tool.".to_owned()
    } else {
        prompt
    };
    let model = std::env::var("ORCHESTRA_MODEL").unwrap_or_else(|_| "claude-opus-5-5".to_owned());

    let mut provider_config = AnthropicConfig::from_env()?;
    // If a safety classifier declines the request, the API retries it on the fallback model it
    // recommends. Beta: remove this line if your organization or model does not have it.
    provider_config.refusal_fallbacks = model == "claude-opus-5-5";
    let provider = AnthropicProvider::new(provider_config)?;

    let mut tools = ToolRegistry::new();
    tools.register(FnTool::new(
        ToolSpec {
            name: "word_count".to_owned(),
            description: "Count the words in a text. Call this whenever the user asks how many \
                          words something has; do not count by hand."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": { "text": { "type": "string", "description": "The text to count." } },
                "required": ["text"],
            }),
        },
        |input: Value| async move {
            let text = input["text"].as_str().ok_or("text must be a string")?;
            Ok(text.split_whitespace().count().to_string())
        },
    ));

    let mut config = AgentConfig::new(model);
    config.system = Some("You are a concise assistant.".to_owned());
    config.effort = Some(Effort::Medium);
    // Show a summary of the model's reasoning; by default the API returns it empty.
    config.provider_options.insert(
        "thinking".to_owned(),
        json!({ "type": "adaptive", "display": "summarized" }),
    );
    let agent = Agent::new(Arc::new(provider), tools, config);

    let cancel = CancellationToken::new();
    tokio::spawn({
        let cancel = cancel.clone();
        async move {
            if tokio::signal::ctrl_c().await.is_ok() {
                cancel.cancel();
            }
        }
    });

    let sink = |event: AgentEvent| match event {
        AgentEvent::TextDelta { text } => {
            print!("{text}");
            let _ = std::io::stdout().flush();
        }
        AgentEvent::ThinkingDelta { text } => eprint!("{text}"),
        AgentEvent::ToolCallStarted { name, input, .. } => eprintln!("\n[tool] {name} {input}"),
        AgentEvent::ToolCallFinished {
            content, is_error, ..
        } => eprintln!(
            "[tool] {} {content}",
            if is_error { "error:" } else { "->" }
        ),
        AgentEvent::Retrying {
            attempt,
            delay_ms,
            error,
        } => eprintln!("[retry {attempt} in {delay_ms} ms] {error}"),
        _ => {}
    };

    let outcome = agent
        .run(vec![Message::user(prompt)], &sink, &cancel)
        .await?;
    println!();
    eprintln!(
        "[{:?}] {} step(s), {} input + {} output tokens ({} read from cache)",
        outcome.finish,
        outcome.steps,
        outcome.usage.input_tokens,
        outcome.usage.output_tokens,
        outcome.usage.cache_read_input_tokens,
    );
    Ok(())
}
