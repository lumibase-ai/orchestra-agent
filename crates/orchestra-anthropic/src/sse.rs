//! Server-Sent Events decoding.

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SseEvent {
    pub event: String,
    pub data: String,
}

/// Turns the bytes of an SSE response into events. Chunks can split anywhere, including inside a
/// UTF-8 sequence, so bytes are buffered and only whole lines are decoded.
#[derive(Debug, Default)]
pub(crate) struct SseDecoder {
    buffer: Vec<u8>,
    event: String,
    data: String,
    has_data: bool,
}

impl SseDecoder {
    pub fn feed(&mut self, chunk: &[u8]) -> Vec<SseEvent> {
        self.buffer.extend_from_slice(chunk);
        let mut events = Vec::new();
        let mut start = 0;
        while let Some(offset) = self.buffer[start..].iter().position(|b| *b == b'\n') {
            let end = start + offset;
            let line = self.buffer[start..end]
                .strip_suffix(b"\r")
                .unwrap_or(&self.buffer[start..end]);
            let line = String::from_utf8_lossy(line).into_owned();
            start = end + 1;
            if let Some(event) = self.line(&line) {
                events.push(event);
            }
        }
        self.buffer.drain(..start);
        events
    }

    fn line(&mut self, line: &str) -> Option<SseEvent> {
        if line.is_empty() {
            let event = self.has_data.then(|| SseEvent {
                event: std::mem::take(&mut self.event),
                data: std::mem::take(&mut self.data),
            });
            self.event.clear();
            self.data.clear();
            self.has_data = false;
            return event;
        }
        if line.starts_with(':') {
            return None; // comment
        }
        let (field, value) = line.split_once(':').unwrap_or((line, ""));
        let value = value.strip_prefix(' ').unwrap_or(value);
        match field {
            "event" => self.event = value.to_owned(),
            "data" => {
                if self.has_data {
                    self.data.push('\n');
                }
                self.data.push_str(value);
                self.has_data = true;
            }
            _ => {}
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(event: &str, data: &str) -> SseEvent {
        SseEvent {
            event: event.to_owned(),
            data: data.to_owned(),
        }
    }

    #[test]
    fn decodes_events_split_at_any_byte() {
        let wire = "event: a\ndata: {\"t\":\"xin chào\"}\n\n: keep-alive\n\nevent: b\r\ndata: 1\r\ndata: 2\r\n\r\n";
        let expected = vec![event("a", "{\"t\":\"xin chào\"}"), event("b", "1\n2")];
        for split in 0..=wire.len() {
            let mut decoder = SseDecoder::default();
            let mut events = decoder.feed(&wire.as_bytes()[..split]);
            events.extend(decoder.feed(&wire.as_bytes()[split..]));
            assert_eq!(events, expected, "split at byte {split}");
        }
    }

    #[test]
    fn holds_an_event_until_its_blank_line() {
        let mut decoder = SseDecoder::default();
        assert!(decoder.feed(b"event: a\ndata: 1\n").is_empty());
        assert_eq!(decoder.feed(b"\n"), vec![event("a", "1")]);
    }
}
