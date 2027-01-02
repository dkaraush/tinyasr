//! Minimal WAV decoding for `TinyASR.transcribe`.

/// Decodes a WAV file (PCM 8/16/24/32-bit or IEEE float 32/64-bit, any channel count
/// up to 64) into mono 16 kHz f32 samples.
pub fn decode(data: &[u8]) -> Result<Vec<f32>, String> {
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err("audio bytes are not a RIFF/WAVE file".into());
    }

    let mut fmt: Option<(u16, u16, u32, u16, u16)> = None;
    let mut payload: Option<&[u8]> = None;
    let mut pos = 12usize;
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]])
            as usize;
        let start = pos + 8;
        let end = start
            .checked_add(size)
            .ok_or_else(|| "bad WAV chunk size".to_string())?;
        if end > data.len() {
            return Err("truncated WAV chunk".into());
        }
        match id {
            b"fmt " => {
                if size < 16 {
                    return Err("WAV fmt chunk too short".into());
                }
                let chunk = &data[start..end];
                let mut tag = u16::from_le_bytes([chunk[0], chunk[1]]);
                let channels = u16::from_le_bytes([chunk[2], chunk[3]]);
                let rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                let block_align = u16::from_le_bytes([chunk[12], chunk[13]]);
                let bits = u16::from_le_bytes([chunk[14], chunk[15]]);
                if tag == 0xFFFE {
                    if size < 40 {
                        return Err("bad WAVE_FORMAT_EXTENSIBLE fmt chunk".into());
                    }
                    tag = u16::from_le_bytes([chunk[24], chunk[25]]);
                }
                fmt = Some((tag, channels, rate, block_align, bits));
            }
            b"data" => payload = Some(&data[start..end]),
            _ => {}
        }
        pos = end + (size & 1);
    }

    let (tag, channels, rate, block_align, bits) =
        fmt.ok_or_else(|| "WAV has no fmt chunk".to_string())?;
    let payload = payload.ok_or_else(|| "WAV has no data chunk".to_string())?;
    if channels == 0 || channels > 64 {
        return Err(format!("unsupported WAV channel count: {channels}"));
    }
    let bytes_per = match (tag, bits) {
        (1, 8) => 1,
        (1, 16) => 2,
        (1, 24) => 3,
        (1, 32) => 4,
        (3, 32) => 4,
        (3, 64) => 8,
        (1, _) => return Err(format!("unsupported WAV PCM bit depth: {bits}")),
        (3, _) => return Err(format!("unsupported WAV float bit depth: {bits}")),
        _ => return Err(format!("unsupported WAV format tag: {tag}")),
    };
    let frame_bytes = bytes_per * channels as usize;
    if block_align != 0 && block_align as usize != frame_bytes {
        return Err("inconsistent WAV block alignment".into());
    }

    let frames = payload.len() / frame_bytes;
    let mut mono = Vec::with_capacity(frames);
    for frame in payload.chunks_exact(frame_bytes) {
        let mut acc = 0.0f64;
        for ch in 0..channels as usize {
            let s = &frame[ch * bytes_per..(ch + 1) * bytes_per];
            let v: f32 = match (tag, bits) {
                (1, 8) => (s[0] as f32 - 128.0) / 128.0,
                (1, 16) => i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0,
                (1, 24) => {
                    let raw = (s[0] as i32) | ((s[1] as i32) << 8) | ((s[2] as i32) << 16);
                    let signed = if raw & 0x0080_0000 != 0 {
                        raw - 0x0100_0000
                    } else {
                        raw
                    };
                    signed as f32 / 8_388_608.0
                }
                (1, 32) => i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32 / 2_147_483_648.0,
                (3, 32) => f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                (3, 64) => {
                    f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]) as f32
                }
                _ => unreachable!(),
            };
            acc += v as f64;
        }
        mono.push((acc / channels as f64) as f32);
    }

    if rate != tinyasr_core::SAMPLE_RATE {
        if !tinyasr_core::lid::RATES.contains(&rate) {
            return Err(format!(
                "unsupported WAV sample rate: {rate} Hz (supported: {}..={})",
                tinyasr_core::lid::RATES.start(),
                tinyasr_core::lid::RATES.end()
            ));
        }
        mono = tinyasr_core::lid::resample(&mono, rate, tinyasr_core::SAMPLE_RATE);
    }
    Ok(mono)
}
