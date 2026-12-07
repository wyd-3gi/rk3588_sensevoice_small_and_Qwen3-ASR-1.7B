//! Local binary pipe for embedding-driven applications.
use anyhow::{Result, ensure};
use open_rknpu2_lm_infer::model::{ModelOptions, dense::DenseBackbone};
use std::{
    io::{self, Read, Write},
    path::PathBuf,
};

#[derive(clap::Parser)]
struct Args {
    model: PathBuf,
    #[arg(long, default_value_t = 2048)]
    context: usize,
    #[arg(long, default_value_t = 192)]
    chunk: usize,
    #[arg(long, default_value_t = 4)]
    threads: usize,
    #[arg(long, default_value_t = 7)]
    npu_mask: u32,
    #[arg(long, default_value_t = 240)]
    cpu_mask: u64,
    #[arg(long, default_value_t = 15)]
    iommu_domain: u32,
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    if args.get(1).is_some_and(|v| v == "--tokenize") {
        ensure!(args.len() == 4, "usage: embedding_backbone --tokenize TOKENIZER TEXT");
        let tokenizer = tokenizers::Tokenizer::from_file(&args[2])
            .map_err(|error| anyhow::anyhow!("load tokenizer: {error}"))?;
        let text = args[3].to_str().ok_or_else(|| anyhow::anyhow!("text is not UTF-8"))?;
        let tokens = tokenizer.encode(text, true)
            .map_err(|error| anyhow::anyhow!("tokenize text: {error}"))?;
        let ids = tokens.get_ids();
        let mut out = io::stdout().lock();
        out.write_all(&(u32::try_from(ids.len())?.to_le_bytes()))?;
        for id in ids {
            out.write_all(&id.to_le_bytes())?;
        }
        return Ok(());
    }
    use clap::Parser;
    let args = Args::parse();
    ensure!((1..=7).contains(&args.npu_mask), "invalid RK3588 core mask");
    let mut options = ModelOptions {
        path: args.model,
        context: args.context,
        chunk: args.chunk,
        prefill_ubatches: 1,
        threads: args.threads,
        npu_mask: args.npu_mask,
        cpu_mask: args.cpu_mask,
        tune: false,
        tune_search: false,
        compress_w8a8: false,
        tune_cache: PathBuf::new(),
        attention_tile: 256,
        vision_dtype: Default::default(),
        experts: Default::default(),
        checkpoints: Default::default(),
        speculation: Default::default(),
    };
    open_rknpu2_lm_infer::npu::configure_cpu(&mut options)?;
    let mut model = DenseBackbone::load_in_domain(options, args.iommu_domain)?;
    let width = model.hidden_size();
    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();
    stdout.write_all(&(width as u32).to_le_bytes())?;
    stdout.flush()?;
    let mut bytes = Vec::new();
    let mut values = Vec::new();
    loop {
        let mut header = [0; 4];
        if stdin.read(&mut header[..1])? == 0 {
            return Ok(());
        }
        stdin.read_exact(&mut header[1..])?;
        let count = i32::from_le_bytes(header);
        let rows = count.unsigned_abs() as usize;
        let start = if count < 0 { 0 } else { model.position() };
        ensure!(
            rows > 0 && rows <= args.context - start,
            "invalid embedding row count"
        );
        bytes.resize(rows * width * 4, 0);
        stdin.read_exact(&mut bytes)?;
        values.clear();
        values.extend(
            bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap())),
        );
        if count < 0 {
            model.reset()?;
        }
        let output = model.forward_embeddings(&values)?;
        bytes.clear();
        bytes.extend(output.iter().flat_map(|v| v.to_le_bytes()));
        stdout.write_all(&bytes)?;
        stdout.flush()?;
    }
}
