use tinyasr::{Event, Models, Options, Session};

// From the repository root, unpack the two model files before running this test:
// gzip -dk models/{bg-sr-hr-bs-sl-mk.tzf,silero_vad.onnx}.gz
// cargo test --release --test finish_silence -- --ignored
#[test]
#[ignore = "requires the uncompressed ASR and VAD models"]
fn finishing_silence_does_not_commit_words() {
    let models = Models::load_file("models/bg-sr-hr-bs-sl-mk.tzf", "models/silero_vad.onnx").unwrap();
    let mut session = Session::new(&models, "sl", Options { beam: 1, ..Default::default() }).unwrap();
    let mut events = session.push(&[0.0; 16_000]);
    events.extend(session.finish());
    for event in events {
        if let Event::Commit(words) = event {
            assert!(words.is_empty(), "unexpected words on silence: {words:?}");
        }
    }
    assert!(session.finish().is_empty());
}
