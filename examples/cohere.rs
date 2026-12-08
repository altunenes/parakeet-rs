/*
Cohere Transcribe 2.0 ASR: offline multilingual transcription, with word times.

Encoder-decoder models supporting 14 languages: Cohere Transcribe 2.0 (2B) and 2.0 Nano (450M).

Download a folder from https://huggingface.co/altunenes/parakeet-rs
(cohere-transcribe-2.0-nano or cohere-transcribe-2.0), or export one with
scripts/export_cohere_transcribe2.py.

Usage:
  cargo run --release --example cohere --features cohere -- \
    <model_dir> <audio.wav> [lang|auto] [verbatim|clean] [timestamps]

Examples:
  cargo run --release --example cohere --features cohere -- ./cohere audio.wav
  cargo run --release --example cohere --features cohere -- ./cohere audio.wav auto clean
  cargo run --release --example cohere --features cohere -- ./cohere audio.wav en verbatim timestamps

Languages: ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh

Long audio is split into chunks of at most 35 s at quiet points, as transformers does.
*/

#[cfg(feature = "cohere")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use parakeet_rs::{CohereASR, ExecutionConfig, TranscriptMode};
    use std::env;
    use std::time::Instant;

    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "Usage: {0} <model_dir> <audio.wav> [lang|auto] [verbatim|clean] [timestamps]",
            args[0]
        );
        std::process::exit(1);
    }

    let model_dir = &args[1];
    let audio_path = &args[2];
    let language = args.get(3).map(String::as_str).unwrap_or("en");

    let mut reader = hound::WavReader::open(audio_path)?;
    let spec = reader.spec();
    if spec.sample_rate != 16000 {
        return Err(format!("Expected 16kHz audio, got {}Hz", spec.sample_rate).into());
    }

    let mut audio: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?,
        hound::SampleFormat::Int => reader
            .samples::<i16>()
            .map(|s| s.map(|v| v as f32 / 32768.0))
            .collect::<Result<Vec<_>, _>>()?,
    };
    if spec.channels > 1 {
        audio = audio
            .chunks(spec.channels as usize)
            .map(|c| c.iter().sum::<f32>() / spec.channels as f32)
            .collect();
    }

    let duration_secs = audio.len() as f32 / 16000.0;
    println!("Audio: {:.2}s, language={}", duration_secs, language);

    println!("Loading Cohere model...");
    let load_start = Instant::now();
    // ONNX Runtime needs an environment; without the `ort` feature this runs on burn.
    #[cfg(feature = "ort")]
    let config = ExecutionConfig::new().with_environment(parakeet_rs::ort::init().build()?);
    #[cfg(not(feature = "ort"))]
    let config = ExecutionConfig::new();
    let mut model = CohereASR::from_pretrained(model_dir, Some(config))?;
    println!("Loaded in {:.2}s", load_start.elapsed().as_secs_f32());

    let start = Instant::now();
    let mut words = Vec::new();
    let language = Some(language).filter(|&l| l != "auto");
    let mode = match args.get(4).map(String::as_str) {
        Some("clean") => TranscriptMode::Clean,
        _ => TranscriptMode::Verbatim,
    };
    let text = if args.get(5).map(String::as_str) == Some("timestamps") {
        let result = model.transcribe_with_timestamps(&audio, language, mode)?;
        words = result.tokens;
        result.text
    } else {
        model.transcribe(&audio, language, mode)?
    };
    let elapsed = start.elapsed().as_secs_f32();

    println!("\n{}", text);
    println!(
        "\nTranscribed in {:.2}s (RTF {:.2}x)",
        elapsed,
        duration_secs / elapsed
    );
    if !words.is_empty() {
        println!("\nWords:");
        for word in &words {
            println!("[{:6.2} - {:6.2}] {}", word.start, word.end, word.text);
        }
    }

    Ok(())
}

#[cfg(not(feature = "cohere"))]
fn main() {
    eprintln!("Rebuild with --features cohere to run this example.");
    std::process::exit(1);
}
