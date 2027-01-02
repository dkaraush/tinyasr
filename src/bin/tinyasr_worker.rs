#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::io::{self, BufWriter, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::time::Instant;

use tinyasr::{Event, Models, Options, Session, Word};

const SAMPLE_RATE: usize = 16_000;
const MAX_FRAME_LEN: usize = 16 * 1024 * 1024;
const MAX_REPLAY_SAMPLES: usize = 20 * SAMPLE_RATE;

const CMD_PING: u8 = 0x00;
const CMD_START: u8 = 0x01;
const CMD_AUDIO: u8 = 0x02;
const CMD_STOP: u8 = 0x03;

const LID_CHECKS: &[(usize, f32)] = &[
    (2 * SAMPLE_RATE, 0.78),
    (5 * SAMPLE_RATE, 0.65),
    (10 * SAMPLE_RATE, 0.60),
];
const LID_FINAL_MIN_SAMPLES: usize = SAMPLE_RATE;
const LID_FINAL_MIN_PROB: f32 = 0.55;

struct Config {
    bind: String,
    models_dir: PathBuf,
    threads: usize,
    default_lang: String,
    beam: usize,
    low_cpu: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:8766".to_string(),
            models_dir: PathBuf::from("/data/local/tmp/tinyasr/models"),
            threads: 4,
            default_lang: "en".to_string(),
            beam: 2,
            low_cpu: true,
        }
    }
}

struct ActiveModel {
    lang: String,
    models: Models,
}

struct State {
    cfg: Config,
    active: Option<ActiveModel>,
    lid: Option<tinyasr::lid::Model>,
    last_lang: String,
}

impl State {
    fn new(cfg: Config) -> Self {
        let last_lang = normalize_lang(&cfg.default_lang).unwrap_or("en").to_string();
        Self {
            cfg,
            active: None,
            lid: None,
            last_lang,
        }
    }

    fn loaded_lang(&self) -> &str {
        self.active.as_ref().map(|a| a.lang.as_str()).unwrap_or("")
    }

    fn ensure_lid(&mut self) -> Result<(), String> {
        if self.lid.is_some() {
            return Ok(());
        }
        let lid_path = self.cfg.models_dir.join("tinylid.bin");
        let vad_path = self.cfg.models_dir.join("silero_vad.onnx");
        let mut lid = tinyasr::lid::Model::from_file(&lid_path)
            .map_err(|e| format!("load {}: {e}", lid_path.display()))?;
        let vad_bytes = fs::read(&vad_path)
            .map_err(|e| format!("read {}: {e}", vad_path.display()))?;
        lid.set_vad(&vad_bytes)
            .map_err(|e| format!("set_vad: {e}"))?;
        lid.set_threads(self.cfg.threads);
        self.lid = Some(lid);
        Ok(())
    }

    fn ensure_model(&mut self, lang: &str) -> Result<(), String> {
        let target = normalize_lang(lang).ok_or_else(|| format!("unsupported lang: {lang}"))?;
        if self.active.as_ref().is_some_and(|a| a.lang == target) {
            return Ok(());
        }
        // Drop the previous model before loading the new one to keep peak RSS low.
        self.active = None;
        let asr_file = model_file_for(target);
        let asr_path = self.cfg.models_dir.join(asr_file);
        let vad_path = self.cfg.models_dir.join("silero_vad.onnx");
        let para_path = self.cfg.models_dir.join("tinypar.tpar");

        let t0 = Instant::now();
        let mut models = Models::load_file(&asr_path, &vad_path)
            .map_err(|e| format!("load {} + {}: {e}", asr_path.display(), vad_path.display()))?;
        if para_path.exists() {
            models
                .set_para_file(Some(&para_path))
                .map_err(|e| format!("set_para {}: {e}", para_path.display()))?;
        }
        models.set_threads(self.cfg.threads);
        eprintln!(
            "loaded model lang={target} file={asr_file} ms={} rss_kb={}",
            t0.elapsed().as_millis(),
            read_rss_kb()
        );
        self.active = Some(ActiveModel {
            lang: target.to_string(),
            models,
        });
        Ok(())
    }
}

fn model_file_for(lang: &str) -> &'static str {
    match lang {
        "id" => "id-ms.tzf",
        _ => "en-ru-uk.tzf",
    }
}

fn normalize_lang(lang: &str) -> Option<&'static str> {
    match lang.trim().to_ascii_lowercase().as_str() {
        "en" | "eng" | "english" => Some("en"),
        "id" | "ind" | "indonesian" | "bahasa" => Some("id"),
        _ => None,
    }
}

fn read_rss_kb() -> u64 {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(tok) = rest.split_whitespace().next() {
                if let Ok(kb) = tok.parse::<u64>() {
                    return kb;
                }
            }
        }
    }
    0
}

fn parse_args() -> Result<Config, String> {
    let mut cfg = Config::default();
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bind" => {
                cfg.bind = args.next().ok_or("--bind requires a value")?;
            }
            "--models-dir" => {
                cfg.models_dir = PathBuf::from(args.next().ok_or("--models-dir requires a value")?);
            }
            "--threads" => {
                let v = args.next().ok_or("--threads requires a value")?;
                cfg.threads = v.parse::<usize>().map_err(|_| "invalid --threads")?.max(1);
            }
            "--default-lang" => {
                let v = args.next().ok_or("--default-lang requires a value")?;
                cfg.default_lang = normalize_lang(&v)
                    .ok_or_else(|| format!("unsupported --default-lang: {v}"))?
                    .to_string();
            }
            "--beam" => {
                let v = args.next().ok_or("--beam requires a value")?;
                cfg.beam = v.parse::<usize>().map_err(|_| "invalid --beam")?.clamp(1, 4);
            }
            "--low-cpu" => cfg.low_cpu = true,
            "--no-low-cpu" => cfg.low_cpu = false,
            "-h" | "--help" => {
                println!(
                    "tinyasr-worker [--bind 127.0.0.1:8766] [--models-dir PATH] [--threads N] [--default-lang en|id] [--beam 1..4] [--low-cpu|--no-low-cpu]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(cfg)
}

fn read_frame(r: &mut TcpStream) -> io::Result<Option<(u8, Vec<u8>)>> {
    let mut hdr = [0u8; 5];
    match r.read_exact(&mut hdr) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let kind = hdr[0];
    let len = u32::from_le_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
    if len > MAX_FRAME_LEN {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("frame too large: {len}"),
        ));
    }
    let mut payload = vec![0u8; len];
    if len > 0 {
        r.read_exact(&mut payload)?;
    }
    Ok(Some((kind, payload)))
}

fn json_escape(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_words(words: &[Word], out: &mut String) {
    out.push('[');
    for (i, w) in words.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"text\":");
        json_escape(&w.text, out);
        out.push_str(&format!(",\"start\":{:.3},\"end\":{:.3}", w.start, w.end));
        if w.join {
            out.push_str(",\"join\":true");
        }
        out.push('}');
    }
    out.push(']');
}

fn write_line(w: &mut BufWriter<TcpStream>, line: &str) -> io::Result<()> {
    w.write_all(line.as_bytes())?;
    w.write_all(b"\n")?;
    w.flush()
}

fn emit_events(w: &mut BufWriter<TcpStream>, events: &[Event]) -> io::Result<()> {
    if events.is_empty() {
        return Ok(());
    }
    let mut line = String::new();
    for ev in events {
        line.clear();
        match ev {
            Event::Commit(words) => {
                line.push_str("{\"type\":\"commit\",\"words\":");
                write_words(words, &mut line);
                line.push('}');
            }
            Event::Replace(words) => {
                line.push_str("{\"type\":\"replace\",\"words\":");
                write_words(words, &mut line);
                line.push('}');
            }
            Event::Partial { open, tail } => {
                line.push_str("{\"type\":\"partial\",\"open\":");
                write_words(open, &mut line);
                line.push_str(",\"tail\":");
                write_words(tail, &mut line);
                line.push('}');
            }
            Event::Eou { at, p } => {
                line.push_str(&format!("{{\"type\":\"eou\",\"at\":{at:.3},\"p\":{p:.3}}}"));
            }
        }
        w.write_all(line.as_bytes())?;
        w.write_all(b"\n")?;
    }
    w.flush()
}

fn emit_error(w: &mut BufWriter<TcpStream>, msg: &str) {
    let mut line = String::from("{\"type\":\"error\",\"message\":");
    json_escape(msg, &mut line);
    line.push('}');
    let _ = write_line(w, &line);
}

fn parse_start_params(payload: &[u8], default_beam: usize) -> (String, usize) {
    let text = String::from_utf8_lossy(payload);
    let mut lang = String::from("auto");
    let mut beam = default_beam;
    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        match k.trim() {
            "lang" => {
                let lv = v.trim().to_ascii_lowercase();
                if lv == "auto" {
                    lang = "auto".to_string();
                } else if let Some(n) = normalize_lang(&lv) {
                    lang = n.to_string();
                }
            }
            "beam" => {
                if let Ok(b) = v.trim().parse::<usize>() {
                    beam = b.clamp(1, 4);
                }
            }
            _ => {}
        }
    }
    (lang, beam)
}

fn s16le_to_f32(bytes: &[u8], out: &mut Vec<f32>) {
    out.clear();
    out.reserve(bytes.len() / 2);
    for chunk in bytes.chunks_exact(2) {
        let sample = i16::from_le_bytes([chunk[0], chunk[1]]);
        out.push(sample as f32 / 32768.0);
    }
}

enum DriveOutcome {
    Done { audio_sec: f64 },
    Switch { lang: String, prob: f32, at_stop: bool },
    Disconnected,
}

fn session_options(beam: usize, low_cpu: bool, t0: Instant) -> Options {
    Options {
        clock: Some(Box::new(move || t0.elapsed().as_secs_f64())),
        decode_rtf: 0.25,
        beam,
        low_cpu,
    }
}

#[allow(clippy::too_many_arguments)]
fn drive_session(
    models: &Models,
    lid: Option<&tinyasr::lid::Model>,
    reader: &mut TcpStream,
    writer: &mut BufWriter<TcpStream>,
    active_lang: &str,
    auto_mode: bool,
    beam: usize,
    low_cpu: bool,
    t0: Instant,
    replay_buf: &mut Vec<f32>,
    initial_replay: bool,
    lid_step: &mut usize,
    lid_confirmed: &mut bool,
    total_samples: &mut usize,
) -> Result<DriveOutcome, String> {
    let mut session = Session::new(models, active_lang, session_options(beam, low_cpu, t0))?;
    let mut pcm = Vec::new();

    if initial_replay && !replay_buf.is_empty() {
        let evs = session.push(replay_buf);
        emit_events(writer, &evs).map_err(|e| format!("write replay events: {e}"))?;
        // Once switched and replayed, drop the buffer to keep memory flat.
        replay_buf.clear();
        replay_buf.shrink_to_fit();
    }

    loop {
        let Some((kind, payload)) =
            read_frame(reader).map_err(|e| format!("read frame: {e}"))?
        else {
            return Ok(DriveOutcome::Disconnected);
        };
        match kind {
            CMD_PING => {
                let mut line = String::from("{\"type\":\"pong\",\"lang\":");
                json_escape(active_lang, &mut line);
                line.push_str(&format!(",\"rss_kb\":{}}}", read_rss_kb()));
                write_line(writer, &line).map_err(|e| format!("write pong: {e}"))?;
            }
            CMD_AUDIO => {
                s16le_to_f32(&payload, &mut pcm);
                if pcm.is_empty() {
                    continue;
                }
                *total_samples += pcm.len();
                if auto_mode && !*lid_confirmed && replay_buf.len() < MAX_REPLAY_SAMPLES {
                    let take = (MAX_REPLAY_SAMPLES - replay_buf.len()).min(pcm.len());
                    replay_buf.extend_from_slice(&pcm[..take]);
                }

                let evs = session.push(&pcm);
                emit_events(writer, &evs).map_err(|e| format!("write events: {e}"))?;

                if auto_mode && !*lid_confirmed {
                    if let Some(lid_model) = lid {
                        if let Some(&(min_samples, min_prob)) = LID_CHECKS.get(*lid_step) {
                            if replay_buf.len() >= min_samples {
                                *lid_step += 1;
                                if let Some((det_lang, prob)) =
                                    lid_model.detect(replay_buf, &["en", "id"])
                                {
                                    eprintln!(
                                        "lid check samples={} lang={det_lang} prob={prob:.3} (min={min_prob:.2})",
                                        replay_buf.len()
                                    );
                                    if prob >= min_prob {
                                        *lid_confirmed = true;
                                        if let Some(norm) = normalize_lang(&det_lang) {
                                            if norm != active_lang {
                                                return Ok(DriveOutcome::Switch {
                                                    lang: norm.to_string(),
                                                    prob,
                                                    at_stop: false,
                                                });
                                            }
                                        }
                                        // Confirmed current language: free replay buffer.
                                        replay_buf.clear();
                                        replay_buf.shrink_to_fit();
                                    }
                                }
                            }
                        } else if replay_buf.len() >= MAX_REPLAY_SAMPLES {
                            // Stop buffering after 20 s to guarantee flat memory for long meetings.
                            *lid_confirmed = true;
                            replay_buf.clear();
                            replay_buf.shrink_to_fit();
                        }
                    }
                }
            }
            CMD_STOP => {
                if auto_mode && !*lid_confirmed && replay_buf.len() >= LID_FINAL_MIN_SAMPLES {
                    if let Some(lid_model) = lid {
                        if let Some((det_lang, prob)) =
                            lid_model.detect(replay_buf, &["en", "id"])
                        {
                            eprintln!(
                                "lid final samples={} lang={det_lang} prob={prob:.3}",
                                replay_buf.len()
                            );
                            *lid_confirmed = true;
                            if prob >= LID_FINAL_MIN_PROB {
                                if let Some(norm) = normalize_lang(&det_lang) {
                                    if norm != active_lang {
                                        return Ok(DriveOutcome::Switch {
                                            lang: norm.to_string(),
                                            prob,
                                            at_stop: true,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
                let evs = session.finish();
                emit_events(writer, &evs).map_err(|e| format!("write final events: {e}"))?;
                return Ok(DriveOutcome::Done {
                    audio_sec: *total_samples as f64 / SAMPLE_RATE as f64,
                });
            }
            other => {
                return Err(format!("unexpected frame type during session: 0x{other:02x}"));
            }
        }
    }
}

fn finish_after_replay(
    models: &Models,
    writer: &mut BufWriter<TcpStream>,
    active_lang: &str,
    beam: usize,
    low_cpu: bool,
    t0: Instant,
    replay_buf: &[f32],
    total_samples: usize,
) -> Result<f64, String> {
    let mut session = Session::new(models, active_lang, session_options(beam, low_cpu, t0))?;
    if !replay_buf.is_empty() {
        let evs = session.push(replay_buf);
        emit_events(writer, &evs).map_err(|e| format!("write replay events: {e}"))?;
    }
    let evs = session.finish();
    emit_events(writer, &evs).map_err(|e| format!("write final events: {e}"))?;
    Ok(total_samples as f64 / SAMPLE_RATE as f64)
}

fn handle_client(state: &mut State, mut reader: TcpStream) {
    let _ = reader.set_nodelay(true);
    let Ok(wstream) = reader.try_clone() else {
        return;
    };
    let mut writer = BufWriter::new(wstream);

    let first = match read_frame(&mut reader) {
        Ok(Some(f)) => f,
        Ok(None) => return,
        Err(e) => {
            emit_error(&mut writer, &format!("read start: {e}"));
            return;
        }
    };

    match first.0 {
        CMD_PING => {
            let mut line = String::from("{\"type\":\"pong\",\"lang\":");
            json_escape(state.loaded_lang(), &mut line);
            line.push_str(&format!(",\"rss_kb\":{}}}", read_rss_kb()));
            let _ = write_line(&mut writer, &line);
        }
        CMD_START => {
            let (req_lang, beam) = parse_start_params(&first.1, state.cfg.beam);
            let auto_mode = req_lang == "auto";
            let mut active_lang = if auto_mode {
                state.last_lang.clone()
            } else {
                req_lang.clone()
            };
            if auto_mode {
                if let Err(e) = state.ensure_lid() {
                    emit_error(&mut writer, &e);
                    return;
                }
            }
            if let Err(e) = state.ensure_model(&active_lang) {
                emit_error(&mut writer, &e);
                return;
            }

            let mut ready = String::from("{\"type\":\"ready\",\"lang\":");
            json_escape(&active_lang, &mut ready);
            ready.push_str(&format!(
                ",\"auto\":{auto_mode},\"beam\":{beam},\"rss_kb\":{}}}",
                read_rss_kb()
            ));
            if write_line(&mut writer, &ready).is_err() {
                return;
            }

            let t0 = Instant::now();
            let mut replay_buf: Vec<f32> = Vec::new();
            let mut initial_replay = false;
            let mut lid_step = 0usize;
            let mut lid_confirmed = !auto_mode;
            let mut total_samples = 0usize;

            loop {
                let outcome = {
                    let models = &state.active.as_ref().unwrap().models;
                    let lid_ref = if auto_mode { state.lid.as_ref() } else { None };
                    drive_session(
                        models,
                        lid_ref,
                        &mut reader,
                        &mut writer,
                        &active_lang,
                        auto_mode,
                        beam,
                        state.cfg.low_cpu,
                        t0,
                        &mut replay_buf,
                        initial_replay,
                        &mut lid_step,
                        &mut lid_confirmed,
                        &mut total_samples,
                    )
                };

                match outcome {
                    Ok(DriveOutcome::Switch { lang, prob, at_stop }) => {
                        if let Err(e) = state.ensure_model(&lang) {
                            emit_error(&mut writer, &e);
                            return;
                        }
                        active_lang = lang.clone();
                        state.last_lang = lang.clone();
                        let mut reset_line = String::from("{\"type\":\"reset\",\"lang\":");
                        json_escape(&active_lang, &mut reset_line);
                        reset_line.push_str(&format!(",\"prob\":{prob:.3}}}"));
                        if write_line(&mut writer, &reset_line).is_err() {
                            return;
                        }
                        if at_stop {
                            let models = &state.active.as_ref().unwrap().models;
                            match finish_after_replay(
                                models,
                                &mut writer,
                                &active_lang,
                                beam,
                                state.cfg.low_cpu,
                                t0,
                                &replay_buf,
                                total_samples,
                            ) {
                                Ok(audio_sec) => {
                                    let mut done = String::from("{\"type\":\"done\",\"lang\":");
                                    json_escape(&active_lang, &mut done);
                                    done.push_str(&format!(
                                        ",\"audio_sec\":{audio_sec:.2},\"rss_kb\":{}}}",
                                        read_rss_kb()
                                    ));
                                    let _ = write_line(&mut writer, &done);
                                }
                                Err(e) => emit_error(&mut writer, &e),
                            }
                            return;
                        }
                        initial_replay = true;
                        lid_confirmed = true;
                        continue;
                    }
                    Ok(DriveOutcome::Done { audio_sec }) => {
                        if !auto_mode || lid_confirmed {
                            state.last_lang = active_lang.clone();
                        }
                        let mut done = String::from("{\"type\":\"done\",\"lang\":");
                        json_escape(&active_lang, &mut done);
                        done.push_str(&format!(
                            ",\"audio_sec\":{audio_sec:.2},\"rss_kb\":{}}}",
                            read_rss_kb()
                        ));
                        let _ = write_line(&mut writer, &done);
                        return;
                    }
                    Ok(DriveOutcome::Disconnected) => {
                        eprintln!("client disconnected before STOP");
                        return;
                    }
                    Err(e) => {
                        eprintln!("session error: {e}");
                        emit_error(&mut writer, &e);
                        return;
                    }
                }
            }
        }
        other => {
            emit_error(&mut writer, &format!("unexpected first frame: 0x{other:02x}"));
        }
    }
}

fn check_models_dir(dir: &Path) {
    for name in ["silero_vad.onnx", "en-ru-uk.tzf", "id-ms.tzf", "tinylid.bin", "tinypar.tpar"] {
        let p = dir.join(name);
        if !p.exists() {
            eprintln!("warning: missing model file {}", p.display());
        }
    }
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    check_models_dir(&cfg.models_dir);
    let bind = cfg.bind.clone();
    let listener = match TcpListener::bind(&bind) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("error: bind {bind}: {e}");
            std::process::exit(1);
        }
    };
    eprintln!(
        "tinyasr-worker listening on {bind} (models={}, threads={}, default_lang={}, beam={}, low_cpu={}, rss_kb={})",
        cfg.models_dir.display(),
        cfg.threads,
        cfg.default_lang,
        cfg.beam,
        cfg.low_cpu,
        read_rss_kb()
    );

    let mut state = State::new(cfg);
    for conn in listener.incoming() {
        match conn {
            Ok(stream) => handle_client(&mut state, stream),
            Err(e) => eprintln!("accept error: {e}"),
        }
    }
}
