use anyhow::{Context, Result, ensure};
use clap::Parser;
use open_rknpu2_lm_infer::model::{ModelOptions, dense::DenseBackbone};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{fs, path::PathBuf, time::Instant};

#[derive(Parser)]
struct Args {
    model: PathBuf,
    #[arg(long)]
    tokens: Option<PathBuf>,
    #[arg(long)]
    audio: Option<PathBuf>,
    #[arg(long, conflicts_with_all = ["tokens", "audio", "first_logits"])]
    packets: Vec<PathBuf>,
    #[arg(long, requires = "packets")]
    logits_dir: Option<PathBuf>,
    #[arg(long, requires = "tokenizer", conflicts_with_all = ["tokens", "audio", "packets", "first_logits"])]
    audio_manifest: Option<PathBuf>,
    #[arg(long, requires = "audio_manifest")]
    tokenizer: Option<PathBuf>,
    #[arg(long)]
    audio_pad: u32,
    #[arg(long, value_delimiter = ',', default_value = "151645,151643")]
    eos: Vec<u32>,
    #[arg(long, default_value_t = 1024)]
    max_tokens: usize,
    #[arg(long, default_value_t = 2048)]
    context: usize,
    #[arg(long, default_value_t = 128)]
    chunk: usize,
    #[arg(long, default_value_t = 7)]
    npu_mask: u32,
    #[arg(long, default_value_t = 3)]
    repeats: usize,
    #[arg(long)]
    warmup_first_only: bool,
    #[arg(long)]
    first_logits: Option<PathBuf>,
}

fn read_words(path: &PathBuf) -> Result<Vec<u32>> {
    let bytes = fs::read(path)?;
    ensure!(bytes.len().is_multiple_of(4), "truncated binary input");
    Ok(bytes.chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap())).collect())
}

fn top_token(logits: &[f32]) -> Result<u32> {
    ensure!(!logits.is_empty(), "empty logits");
    let mut best = 0;
    for (i, &value) in logits.iter().enumerate() {
        ensure!(value.is_finite(), "nonfinite logit at index {i}");
        if value > logits[best] {
            best = i;
        }
    }
    Ok(best.try_into()?)
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!((1..=7).contains(&args.npu_mask), "invalid core mask");
    ensure!(args.max_tokens > 0 && args.repeats > 0, "invalid repetition or generation limit");
    ensure!(args.audio_manifest.is_some() || !args.packets.is_empty() || (args.tokens.is_some() && args.audio.is_some()), "supply --audio-manifest, --packets or both --tokens and --audio");
    let mut options = ModelOptions {
        path: args.model.clone(), context: args.context, chunk: args.chunk,
        prefill_ubatches: 1, threads: 4, npu_mask: args.npu_mask, cpu_mask: 240,
        tune: false, tune_search: false, compress_w8a8: false, tune_cache: PathBuf::new(),
        attention_tile: 256, vision_dtype: Default::default(), experts: Default::default(),
        checkpoints: Default::default(), speculation: Default::default(),
    };
    open_rknpu2_lm_infer::npu::configure_cpu(&mut options)?;
    let start = Instant::now();
    let mut model = DenseBackbone::load(options)?;
    let load_ms = start.elapsed().as_secs_f64() * 1000.0;
    if let Some(path) = &args.audio_manifest {
        if measure_audio(&mut model, &args, load_ms, path)? {
            std::process::exit(3);
        }
    } else if args.packets.is_empty() {
        measure(
            &mut model, &args, load_ms, None,
            args.tokens.as_ref().context("missing tokens")?,
            args.audio.as_ref().context("missing audio")?, args.first_logits.as_ref(), 1,
        )?;
    } else {
        for (index, packet) in args.packets.iter().enumerate() {
            let name = packet.file_name().and_then(|x| x.to_str()).context("invalid packet name")?;
            let logits = args.logits_dir.as_ref().map(|dir| dir.join(format!("{name}.f32")));
            measure(
                &mut model, &args, load_ms, Some(name),
                &packet.join("tokens.u32"), &packet.join("audio.f32"), logits.as_ref(),
                usize::from(!args.warmup_first_only || index == 0),
            )?;
        }
    }
    Ok(())
}

fn measure(
    model: &mut DenseBackbone, args: &Args, load_ms: f64, case: Option<&str>,
    tokens_path: &PathBuf, audio_path: &PathBuf, first_logits: Option<&PathBuf>,
    warmups: usize,
) -> Result<()> {
    let token_ids = read_words(tokens_path)?;
    for row in measure_tokens(model, args, load_ms, case, &token_ids, audio_path, first_logits, warmups)? {
        println!("{row}");
    }
    Ok(())
}

fn measure_tokens(
    model: &mut DenseBackbone, args: &Args, load_ms: f64, case: Option<&str>,
    token_ids: &[u32], audio_path: &PathBuf, first_logits: Option<&PathBuf>, warmups: usize,
) -> Result<Vec<Value>> {
    let audio: Vec<f32> = read_words(audio_path)?.into_iter().map(f32::from_bits).collect();
    let width = model.hidden_size();
    let pads = token_ids.iter().filter(|&&id| id == args.audio_pad).count();
    ensure!(pads > 0 && audio.len() == pads * width, "audio embedding count differs from prompt");
    ensure!(token_ids.len() < args.context, "prompt leaves no context for generation");
    ensure!(audio.iter().all(|x| x.is_finite()), "audio embedding contains a nonfinite value");
    let mut prompt = vec![0.0; token_ids.len() * width];
    let mut audio_rows = audio.chunks_exact(width);
    for (row, &id) in prompt.chunks_exact_mut(width).zip(token_ids) {
        if id == args.audio_pad {
            row.copy_from_slice(audio_rows.next().context("missing audio row")?);
        } else {
            model.embed_token(id, row)?;
        }
    }

    let mut embedding = vec![0.0; width];
    let limit = args.max_tokens.min(args.context - token_ids.len());
    let mut rows = Vec::new();
    for run in 0..args.repeats + warmups {
        model.reset()?;
        let start = Instant::now();
        let first = model.forward_logits(&prompt)?;
        let mut next = top_token(first)?;
        let prefill_ms = start.elapsed().as_secs_f64() * 1000.0;
        if run + 1 == args.repeats + warmups && let Some(path) = first_logits {
            fs::write(path, first.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())?;
        }

        let prefill_head_ms = model.head_elapsed_ms();
        let decode_start = Instant::now();
        let mut tokens = Vec::new();
        let mut decode_steps = 0;
        while tokens.len() < limit && !args.eos.contains(&next) {
            tokens.push(next);
            if tokens.len() == limit {
                break;
            }
            model.embed_token(next, &mut embedding)?;
            next = top_token(model.forward_logits(&embedding)?)?;
            decode_steps += 1;
        }
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        rows.push(json!({
            "run": run, "warmup": run < warmups, "npu_mask": args.npu_mask,
            "load_ms": load_ms, "prefill_tokens": token_ids.len(), "prefill_ms": prefill_ms,
            "audio_tokens": pads, "decode_steps": decode_steps, "decode_ms": decode_ms,
            "prefill_head_ms": prefill_head_ms, "decode_head_ms": model.head_elapsed_ms() - prefill_head_ms,
            "tokens": tokens, "eos": args.eos.contains(&next), "case": case
        }));
    }
    Ok(rows)
}


#[derive(Deserialize)]
struct AudioManifest {
    encoder_load_ms: f64,
    segments: Vec<AudioSegment>,
}

#[derive(Deserialize)]
struct AudioSegment {
    audio: PathBuf,
    start_sample: usize,
    end_sample: usize,
    mel_ms: f64,
    encoder_ms: f64,
}

fn median(rows: &[Value], key: &str) -> Result<f64> {
    let mut values = rows.iter().map(|row| row[key].as_f64().context("missing timing"))
        .collect::<Result<Vec<_>>>()?;
    ensure!(!values.is_empty(), "missing measured run");
    values.sort_by(f64::total_cmp);
    Ok((values[values.len() / 2] + values[(values.len() - 1) / 2]) / 2.0)
}

fn measure_audio(model: &mut DenseBackbone, args: &Args, load_ms: f64, path: &PathBuf) -> Result<bool> {
    const PAD: &str = "<|audio_pad|>";
    let manifest: AudioManifest = serde_json::from_slice(&fs::read(path)?)?;
    let tokenizer = tokenizers::Tokenizer::from_file(args.tokenizer.as_ref().context("missing tokenizer")?)
        .map_err(|error| anyhow::anyhow!("cannot open tokenizer: {error}"))?;
    ensure!(tokenizer.token_to_id(PAD) == Some(args.audio_pad), "incompatible Qwen3-ASR tokenizer");
    let directory = path.parent().context("missing audio directory")?;
    let (mut mel_ms, mut encoder_ms, mut prefill_ms, mut decode_ms) = (0.0, 0.0, 0.0, 0.0);
    let mut end_sample = 0;
    let mut capped_segments = 0;
    let mut segments = Vec::new();
    let mut texts = Vec::new();

    for segment in &manifest.segments {
        ensure!(segment.start_sample == end_sample && segment.end_sample > end_sample, "invalid PCM segment span");
        let path = directory.join(&segment.audio);
        let stride = (model.hidden_size() as u64) * 4;
        let size = fs::metadata(&path)?.len();
        ensure!(size > 0 && size.is_multiple_of(stride), "incompatible audio embeddings");
        let audio_tokens = usize::try_from(size / stride)?;
        ensure!(audio_tokens < args.context, "audio exceeds decoder context; use shorter segments");
        let prompt = format!(
            "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>{}<|audio_end|><|im_end|>\n<|im_start|>assistant\n",
            PAD.repeat(audio_tokens)
        );
        let input = tokenizer.encode(prompt, false)
            .map_err(|error| anyhow::anyhow!("cannot tokenize ASR prompt: {error}"))?;
        let warmups = usize::from(segments.is_empty());
        let rows = measure_tokens(model, args, load_ms, None, input.get_ids(), &path, None, warmups)?;
        let rows = &rows[warmups..];
        let ids = serde_json::from_value::<Vec<u32>>(rows[0]["tokens"].clone())?;
        let decoded = tokenizer.decode(&ids, false)
            .map_err(|error| anyhow::anyhow!("cannot decode ASR output: {error}"))?;
        let (language, text) = match decoded.split_once("<asr_text>") {
            Some((tag, text)) => (Some(tag.trim_start_matches("language ").trim()), text.trim()),
            None => (None, decoded.trim()),
        };
        if !text.is_empty() {
            texts.push(text.to_owned());
        }
        let prefill = median(rows, "prefill_ms")?;
        let decode = median(rows, "decode_ms")?;
        let eos = rows.iter().all(|row| row["eos"].as_bool() == Some(true));
        capped_segments += usize::from(!eos);
        mel_ms += segment.mel_ms;
        encoder_ms += segment.encoder_ms;
        prefill_ms += prefill;
        decode_ms += decode;
        end_sample = segment.end_sample;
        segments.push(json!({
            "start_sample": segment.start_sample, "end_sample": end_sample, "audio_tokens": audio_tokens,
            "text": text, "language": language, "eos": eos, "mel_ms": segment.mel_ms,
            "encoder_ms": segment.encoder_ms, "prefill_ms": prefill, "decode_ms": decode,
        }));
    }
    ensure!(end_sample > 0, "empty audio manifest");
    let audio_seconds = end_sample as f64 / 16000.0;
    println!("{}", json!({
        "text": texts.join(" "), "audio_seconds": audio_seconds,
        "rtf": (mel_ms + encoder_ms + prefill_ms + decode_ms) / (1000.0 * audio_seconds),
        "encoder_load_ms": manifest.encoder_load_ms, "decoder_load_ms": load_ms,
        "mel_ms": mel_ms, "encoder_ms": encoder_ms, "prefill_ms": prefill_ms, "decode_ms": decode_ms,
        "capped_segments": capped_segments, "segments": segments,
    }));
    Ok(capped_segments != 0)
}
