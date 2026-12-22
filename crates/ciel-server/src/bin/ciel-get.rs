//! ciel-get — download a GGUF model from Hugging Face.
//!
//! Example:
//!   cargo run -p ciel-server --bin ciel-get -- \
//!     bartowski/Qwen2.5-1.5B-Instruct-GGUF Qwen2.5-1.5B-Instruct-Q4_K_M.gguf

use std::io::Write;
use std::path::PathBuf;

use clap::Parser;
use tokio::io::AsyncWriteExt;
use tokio_stream::StreamExt;

#[derive(Parser, Debug)]
#[command(
    name = "ciel-get",
    about = "Download a GGUF model file from Hugging Face"
)]
struct Args {
    /// Repo id, e.g. bartowski/Qwen2.5-1.5B-Instruct-GGUF
    repo: String,

    /// File name inside the repo, e.g. Qwen2.5-1.5B-Instruct-Q4_K_M.gguf
    file: String,

    /// Destination directory
    #[arg(long, short, default_value = "models")]
    dest: PathBuf,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let url = format!(
        "https://huggingface.co/{}/resolve/main/{}",
        args.repo.trim_start_matches("https://huggingface.co/"),
        args.file
    );

    std::fs::create_dir_all(&args.dest)?;
    let out = args.dest.join(&args.file);

    println!("[ciel-get] {url}");
    let resp = reqwest::get(&url).await?.error_for_status()?;
    let total = resp.content_length().unwrap_or(0);

    let mut file = tokio::fs::File::create(&out).await?;
    let mut downloaded: u64 = 0;
    let mut last_pct: u64 = 0;

    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        file.write_all(&chunk).await?;
        downloaded += chunk.len() as u64;

        if total > 0 {
            let pct = downloaded
                .saturating_mul(100)
                .checked_div(total)
                .unwrap_or(0);
            if pct >= last_pct + 2 || pct == 100 {
                last_pct = pct;
                print!(
                    "\r[ciel-get] {pct:>3}% ({:.0} MiB / {:.0} MiB)   ",
                    downloaded as f64 / (1024.0 * 1024.0),
                    total as f64 / (1024.0 * 1024.0)
                );
                std::io::stdout().flush()?;
            }
        }
    }
    file.shutdown().await?;
    println!("\n[ciel-get] saved to {}", out.display());
    Ok(())
}
