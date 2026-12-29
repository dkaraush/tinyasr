# Streaming speech recognition on iPhone

This SwiftUI example shows partial results as you speak and finalizes the transcript when you stop. It uses the tinyasr C API, AVAudioEngine and a bundled English model. Audio stays on the device. Recording stops when the app enters the background or audio is interrupted.

## Build

Use a Mac with Xcode 16 or later, Rust with edition 2024 support, and a physical iPhone running iOS 17 or later. From the repository root run

```sh
rustup target add aarch64-apple-ios
./ios/prepare.sh
```

1. Create an iOS App in Xcode using SwiftUI, Swift 5 language mode, nonisolated default actor isolation and an iOS 17 deployment target. Choose your signing team.
2. Replace the generated app entry point with [TinyASRDemo.swift](TinyASRDemo.swift). Keep only one `@main` type.
3. Copy the four files from `target/ios` into the project root next to the Xcode project. Link `libtinyasr.a` under **Build Phases → Link Binary With Libraries**. Include `en.tzf` and `vad.onnx` in **Copy Bundle Resources**.
4. Set **Objective-C Bridging Header** to `$(SRCROOT)/tinyasr.h`. Add **Privacy - Microphone Usage Description** to the app's Info settings with a description such as “Transcribe speech on this iPhone.”
5. Run on the phone. Tap **Record**, grant microphone access, speak, then tap **Stop**. Try a second recording to check that earlier text is preserved without duplicating partial results.

The library targets iOS devices. An Apple silicon simulator requires a separate `aarch64-apple-ios-sim` build.

## How it works

The audio tap copies microphone frames before returning. A serial queue converts them to mono 16 kHz Float32 samples and calls the streaming decoder. Each call consumes its JSON events immediately because tinyasr owns the returned strings. Committed words persist, and each partial update replaces the previous preview. Stop queues the final decode after the pending buffers.

For another language, bundle its uncompressed model under the language code, such as `es.tzf`, and change the argument of `recorder.start` to match. The selected model must support that code.
