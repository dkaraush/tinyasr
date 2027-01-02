import AVFoundation
import SwiftUI

struct Failure: LocalizedError {
  let message: String
  var errorDescription: String? { message }
}

final class Decoder {
  // Keep all session calls on this serial queue. Returned C strings expire on the next call.
  let queue = DispatchQueue(label: "speech", qos: .userInitiated)
  var model: OpaquePointer?
  var stream: OpaquePointer?
  var committed = ""
  var partial = ""
  init(_ language: String) throws {
    guard let file = Bundle.main.path(forResource: language, ofType: "tzf"),
      let vad = Bundle.main.path(forResource: "vad", ofType: "onnx")
    else { throw Failure(message: "Language pack missing.") }
    var err = [CChar](repeating: 0, count: 512)
    model = tinyasr_load_file(file, vad, &err, 512)
    guard model != nil else { throw Failure(message: String(cString: err)) }
    tinyasr_set_threads(model, 2)
    stream = tinyasr_session_new(model, language, nil, 0, 0, &err, 512)
    guard stream != nil else { throw Failure(message: String(cString: err)) }
  }
  deinit {
    tinyasr_session_free(stream)
    tinyasr_free(model)
  }

  func read(_ ptr: UnsafePointer<CChar>?) -> String {
    typealias Item = [String: Any]
    if let ptr,
      let events = (try? JSONSerialization.jsonObject(with: Data(String(cString: ptr).utf8)))
        as? [Item]
    {
      for event in events {
        func words(_ key: String) -> String {
          (event[key] as? [Item] ?? []).map {
            ($0["join"] as? Bool == true ? "" : " ") + ($0["text"] as? String ?? "")
          }.joined()
        }
        switch event["type"] as? String {
        case "commit":
          committed += words("words")
          partial = ""
        case "partial": partial = words("open") + words("tail")
        default: break
        }
      }
    }
    return (committed + partial).trimmingCharacters(in: .whitespacesAndNewlines)
  }

  func finish() -> String {
    partial = ""
    return read(tinyasr_session_finish(stream))
  }

  func push(_ pcm: AVAudioPCMBuffer, _ converter: AVAudioConverter) -> String? {
    let size =
      AVAudioFrameCount(ceil(Double(pcm.frameLength) * 16000 / pcm.format.sampleRate)) + 128
    guard let out = AVAudioPCMBuffer(pcmFormat: converter.outputFormat, frameCapacity: size) else {
      return nil
    }
    var sent = false
    var error: NSError?
    converter.convert(to: out, error: &error) { _, status in
      if sent {
        status.pointee = .noDataNow
        return nil
      }
      sent = true
      status.pointee = .haveData
      return pcm
    }
    guard error == nil, let samples = out.floatChannelData?[0] else { return nil }
    return read(tinyasr_session_push(stream, samples, Int(out.frameLength)))
  }
}

final class Recorder: ObservableObject {
  @Published var text = ""
  @Published var status = "Ready"
  @Published var busy = false
  @Published var live = false
  var engine: AVAudioEngine?
  var decoder: Decoder?
  var prefix = ""
  @MainActor func start(_ lang: String) async {
    guard !busy && !live else { return }
    busy = true
    status = "Preparing…"
    defer { busy = false }
    guard await AVAudioApplication.requestRecordPermission() else {
      status = "Allow microphone access in Settings."
      return
    }
    let audio = AVAudioSession.sharedInstance()
    do {
      let recognizer = try await Task.detached(priority: .userInitiated) { try Decoder(lang) }.value
      guard UIApplication.shared.applicationState == .active else {
        status = "Ready"
        return
      }
      try audio.setCategory(.record, mode: .measurement)
      try audio.setActive(true)
      let audioEngine = AVAudioEngine()
      let node = audioEngine.inputNode
      let inputFormat = node.outputFormat(forBus: 0)
      guard inputFormat.channelCount > 0, inputFormat.sampleRate > 0, !inputFormat.isInterleaved,
        inputFormat.commonFormat == .pcmFormatFloat32,
        let mono = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1),
        let converter = AVAudioConverter(from: inputFormat, to: mono)
      else { throw Failure(message: "Microphone unavailable.") }
      prefix = text.isEmpty ? "" : text + "\n"
      decoder = recognizer
      engine = audioEngine
      node.installTap(onBus: 0, bufferSize: 4096, format: inputFormat) { [weak self] buffer, _ in
        // The input tap owns the buffer. Copy its frames before returning.
        guard
          let copy = AVAudioPCMBuffer(pcmFormat: inputFormat, frameCapacity: buffer.frameLength),
          let source = buffer.floatChannelData, let destination = copy.floatChannelData
        else { return }
        copy.frameLength = buffer.frameLength
        for channel in 0..<Int(inputFormat.channelCount) {
          destination[channel].update(from: source[channel], count: Int(copy.frameLength))
        }
        recognizer.queue.async { [weak self] in
          let result = recognizer.push(copy, converter)
          DispatchQueue.main.async { [weak self] in
            guard let self, self.decoder === recognizer, self.live else { return }
            if let result { self.text = self.prefix + result } else { self.stop() }
          }
        }
      }
      try audioEngine.start()
      live = true
      status = "Listening…"
    } catch {
      engine?.inputNode.removeTap(onBus: 0)
      engine = nil
      decoder = nil
      try? audio.setActive(false, options: .notifyOthersOnDeactivation)
      status = error.localizedDescription
    }
  }

  func stop() {
    guard live, let recognizer = decoder else { return }
    live = false
    busy = true
    status = "Finishing…"
    engine?.stop()
    engine?.inputNode.removeTap(onBus: 0)
    engine = nil
    try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    recognizer.queue.async {
      let result = recognizer.finish()
      DispatchQueue.main.async {
        self.text = (self.prefix + result).trimmingCharacters(in: .whitespacesAndNewlines)
        self.status = result.isEmpty ? "No speech detected" : "Ready"
        self.decoder = nil
        self.busy = false
      }
    }
  }
}

@main
struct TinyASRDemo: App {
  @StateObject private var recorder = Recorder()
  @Environment(\.scenePhase) private var phase
  var body: some Scene {
    WindowGroup {
      VStack(spacing: 16) {
        ScrollView {
          Text(recorder.text).textSelection(.enabled)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        Text(recorder.status).foregroundStyle(.secondary)
        Button(recorder.live ? "Stop" : "Record") {
          if recorder.live {
            recorder.stop()
          } else {
            Task { await recorder.start("en") }
          }
        }
        .buttonStyle(.borderedProminent)
        .disabled(recorder.busy)
      }
      .padding()
      .onChange(of: phase) { _, state in
        if state == .background { recorder.stop() }
      }
      .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification))
      { _ in
        recorder.stop()
      }
    }
  }
}
