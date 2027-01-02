//! Compressed audio decoding (MP3, M4A/MP4, WebM/MKV, OGG, FLAC) built on Symphonia.

use std::io::Cursor;

use symphonia::core::codecs::audio::{AudioDecoderOptions, well_known::CODEC_ID_OPUS};
use symphonia::core::codecs::registry::CodecRegistry;
use symphonia::core::common::Tier;
use symphonia::core::errors::Error;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia_opus::OpusDecoder;

fn codec_registry() -> CodecRegistry {
    let mut registry = CodecRegistry::new();
    symphonia::default::register_enabled_codecs(&mut registry);
    registry.register_audio_decoder_at_tier::<OpusDecoder>(Tier::Fallback);
    registry
}

fn append_track(
    ready: &mut Vec<f32>,
    interleaved: &mut Vec<f32>,
    buf: &symphonia::core::audio::GenericAudioBufferRef<'_>,
    trim_start: usize,
    trim_end: usize,
) {
    let spec = buf.spec();
    let channels = spec.channels().count();
    if channels == 0 {
        return;
    }
    let frames = buf.frames();
    if frames == 0 {
        return;
    }
    interleaved.resize(buf.samples_interleaved(), 0.0);
    buf.copy_to_slice_interleaved(interleaved.as_mut_slice());

    let skip = trim_start.min(frames);
    let valid = frames.saturating_sub(skip).saturating_sub(trim_end);
    if valid == 0 {
        return;
    }
    let range = skip * channels..(skip + valid) * channels;
    let samples = &interleaved[range];

    if channels == 1 {
        ready.extend_from_slice(samples);
    } else {
        let inv = 1.0f32 / channels as f32;
        for frame in samples.chunks_exact(channels) {
            let sum: f32 = frame.iter().sum();
            ready.push(sum * inv);
        }
    }
}

/// Decodes an MP3, M4A/MP4, WebM/MKV, OGG or FLAC stream into mono 16 kHz f32 samples.
///
/// `extension` is only a probe hint; the format is detected from the stream content.
pub fn decode(data: &[u8], extension: Option<&str>) -> Result<Vec<f32>, String> {
    let source = MediaSourceStream::new(Box::new(Cursor::new(data)), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = extension {
        hint.with_extension(ext);
    }

    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            source,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| format!("unsupported or invalid audio format: {e}"))?;

    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| "audio file has no audio track".to_string())?;
    let track_id = track.id;
    let codec_params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .ok_or_else(|| "audio track has no audio codec parameters".to_string())?
        .clone();
    let is_opus = codec_params.codec == CODEC_ID_OPUS;

    let registry = codec_registry();
    let mut decoder = registry
        .make_audio_decoder(&codec_params, &AudioDecoderOptions::default())
        .map_err(|e| format!("unsupported audio codec: {e}"))?;

    let mut ready = Vec::new();
    let mut interleaved = Vec::new();
    let mut rate: Option<u32> = None;
    let mut decoded_frames = 0usize;

    while let Some(packet) = format
        .next_packet()
        .map_err(|e| format!("invalid audio stream: {e}"))?
    {
        if packet.track_id != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(buf) => buf,
            Err(Error::DecodeError(_)) | Err(Error::IoError(_)) => continue,
            Err(Error::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => return Err(format!("cannot decode audio packet: {e}")),
        };

        let packet_rate = decoded.spec().rate();
        if packet_rate == 0 {
            continue;
        }
        if let Some(previous) = rate {
            if previous != packet_rate {
                return Err(format!(
                    "audio sample rate changed while decoding ({previous} Hz to {packet_rate} Hz)"
                ));
            }
        } else {
            rate = Some(packet_rate);
        }

        // Symphonia's MP3 and Vorbis decoders trim gapless delay/padding themselves;
        // the Opus decoder leaves it to the caller.
        let (trim_start, trim_end) = if is_opus {
            (
                packet.trim_start.get() as usize,
                packet.trim_end.get() as usize,
            )
        } else {
            (0, 0)
        };
        decoded_frames += decoded.frames();
        append_track(&mut ready, &mut interleaved, &decoded, trim_start, trim_end);
    }

    let Some(rate) = rate else {
        return Err("audio contains no decodable samples".to_string());
    };
    if decoded_frames == 0 {
        return Err("audio contains no decodable samples".to_string());
    }

    if rate != tinyasr_core::SAMPLE_RATE {
        if !tinyasr_core::lid::RATES.contains(&rate) {
            return Err(format!(
                "unsupported sample rate: {rate} Hz (supported: {}..={})",
                tinyasr_core::lid::RATES.start(),
                tinyasr_core::lid::RATES.end()
            ));
        }
        ready = tinyasr_core::lid::resample(&ready, rate, tinyasr_core::SAMPLE_RATE);
    }
    Ok(ready)
}
