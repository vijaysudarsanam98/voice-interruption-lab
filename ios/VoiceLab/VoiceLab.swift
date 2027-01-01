import AVFoundation
import AVKit
import SwiftUI

struct Connection: Decodable {
    let url: URL
    let key: String
    let certificate: Data
}

// Trust only the local lab CA packaged by the Mac for this session.
final class Trust: NSObject, URLSessionDelegate {
    let certificate: Data
    init(_ certificate: Data) { self.certificate = certificate }

    func urlSession(_ session: URLSession, didReceive challenge: URLAuthenticationChallenge,
                    completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
        guard let trust = challenge.protectionSpace.serverTrust,
              let root = SecCertificateCreateWithData(nil, certificate as CFData),
              SecTrustSetAnchorCertificates(trust, [root] as CFArray) == errSecSuccess,
              SecTrustSetAnchorCertificatesOnly(trust, true) == errSecSuccess,
              SecTrustEvaluateWithError(trust, nil)
        else { return completionHandler(.cancelAuthenticationChallenge, nil) }
        completionHandler(.useCredential, URLCredential(trust: trust))
    }
}

struct Update: Decodable {
    var status: String?
    var transcript: String?
    var answer: String?
    var caption_notice: String?
    var enrollment: Double?
    var similarity: Double?
    var interruptions: Int?
    var error: String?
}

// One producer, the input tap. Keep packet boundaries independent of hardware buffers.
final class Packets {
    var sequence: UInt32 = 0
    var pending = Data()
    let size: Int
    init(rate: Int) { size = 4 * (rate / 100) }

    func push(_ buffer: AVAudioPCMBuffer, to sink: AsyncStream<Data>.Continuation) {
        guard let channel = buffer.floatChannelData?[0] else { return }
        pending.append(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)))
        while pending.count >= size {
            var packet = withUnsafeBytes(of: sequence.littleEndian) { Data($0) }
            packet.append(pending.prefix(size))
            pending.removeFirst(size)
            sequence &+= 1
            sink.yield(packet)
        }
    }
}

@MainActor
final class Call: ObservableObject {
    @Published var state = Update()
    @Published var running = false
    @Published var threshold = 0.50
    private var session: URLSession?
    private var engine: AVAudioEngine?
    private var player: AVAudioPlayerNode?
    private var current: UInt32?
    private var receiver: Task<Void, Never>?
    private var sender: Task<Void, Never>?
    private let format = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1)!

    func end(_ message: String? = nil) {
        receiver?.cancel()
        sender?.cancel()
        current = nil
        player?.stop()
        engine?.stop()
        engine?.inputNode.removeTap(onBus: 0)
        engine = nil
        player = nil
        session?.invalidateAndCancel()
        session = nil
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        UIApplication.shared.isIdleTimerDisabled = false
        state = Update(error: message)
        running = false
    }

    func start() {
        running = true
        state = Update(status: "Connecting")
        receiver = Task {
            do {
                guard let file = Bundle.main.url(forResource: "Connection", withExtension: "json")
                else { return end("Start voice-lab phone --ios and rebuild in Xcode.") }
                let config = try JSONDecoder().decode(Connection.self, from: Data(contentsOf: file))
                let allowed = await AVAudioApplication.requestRecordPermission()
                try Task.checkCancellation()
                guard allowed else { return end("Allow microphone access in Settings.") }
                let audio = AVAudioSession.sharedInstance()
                try audio.setCategory(.playAndRecord, mode: .default, options: .defaultToSpeaker)
                try audio.setPreferredIOBufferDuration(0.01)
                try audio.setActive(true)
                let graph = AVAudioEngine()
                let input = graph.inputNode
                let source = input.outputFormat(forBus: 0)
                let rate = Int(source.sampleRate)
                guard rate > 0, source.channelCount > 0, !source.isInterleaved,
                      source.commonFormat == .pcmFormatFloat32 else { return end("Unsupported microphone format.") }
                let output = AVAudioPlayerNode()
                graph.attach(output)
                graph.connect(output, to: graph.mainMixerNode, format: format)
                let client = URLSession(configuration: .ephemeral, delegate: Trust(config.certificate), delegateQueue: nil)
                session = client
                let ws = client.webSocketTask(with: config.url)
                ws.resume()
                let hello: [String: Any] = ["key": config.key, "rate": rate, "session": "chat",
                    "playback": "phone", "threshold": 0.5, "minimum": 96, "match": threshold,
                    "scenario": "conversation", "mode": "speakers", "expected": "unknown"]
                let data = try JSONSerialization.data(withJSONObject: hello)
                try await ws.send(.string(String(decoding: data, as: UTF8.self)))
                let response = try await ws.receive()
                try Task.checkCancellation()
                guard case .string("ready") = response else {
                    if case .string(let text) = response,
                       let error = try? JSONDecoder().decode(Update.self, from: Data(text.utf8)).error {
                        return end(error)
                    }
                    return end("Session expired. Rebuild the app in Xcode.")
                }
                let (packets, sink) = AsyncStream<Data>.makeStream(bufferingPolicy: .bufferingNewest(15))
                let packer = Packets(rate: rate)
                input.installTap(onBus: 0, bufferSize: AVAudioFrameCount(rate / 100), format: source) {
                    buffer, _ in packer.push(buffer, to: sink)
                }
                engine = graph
                player = output
                try graph.start()
                UIApplication.shared.isIdleTimerDisabled = true
                sender = Task {
                    do {
                        for await packet in packets { try await ws.send(.data(packet)) }
                    } catch { if !Task.isCancelled { end(error.localizedDescription) } }
                }
                while !Task.isCancelled {
                    let message = try await ws.receive()
                    try Task.checkCancellation()
                    switch message {
                    case .data(let bytes):
                        try play(bytes, output, ws)
                    case .string(let text):
                        if text == "done" { return end() }
                        if text.hasPrefix("stop:") {
                            if UInt32(text.dropFirst(5)) == current {
                                current = nil
                                output.stop()
                            }
                        } else {
                            state = try JSONDecoder().decode(Update.self, from: Data(text.utf8))
                            if let error = state.error { return end(error) }
                        }
                    @unknown default: return end("Unknown message")
                    }
                }
            } catch {
                if !Task.isCancelled { end(error.localizedDescription) }
            }
        }
    }

    private func play(_ bytes: Data, _ output: AVAudioPlayerNode, _ ws: URLSessionWebSocketTask) throws {
        guard bytes.count > 4, bytes.count % 4 == 0 else { throw URLError(.cannotDecodeContentData) }
        let id = bytes.withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) }
        let frames = AVAudioFrameCount((bytes.count - 4) / 4)
        guard let pcm = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames),
              let channel = pcm.floatChannelData?[0] else { throw URLError(.cannotDecodeContentData) }
        pcm.frameLength = frames
        bytes.copyBytes(to: UnsafeMutableRawBufferPointer(start: channel, count: bytes.count - 4), from: 4..<bytes.count)
        output.stop()
        current = id
        let identity = ObjectIdentifier(output)
        output.scheduleBuffer(pcm, completionCallbackType: .dataPlayedBack) { [weak self] _ in
            Task { @MainActor in
                guard let self, let active = self.player, ObjectIdentifier(active) == identity, self.current == id else { return }
                self.current = nil
                try? await ws.send(.string("ended:\(id)"))
            }
        }
        output.play()
    }
}

private struct DemoPlayer: View {
    @Environment(\.dismiss) private var dismiss
    @State private var player: AVPlayer

    init(url: URL) {
        _player = State(initialValue: AVPlayer(url: url))
    }

    var body: some View {
        NavigationStack {
            VideoPlayer(player: player)
                .navigationTitle("Interruption demo")
                .navigationBarTitleDisplayMode(.inline)
                .toolbar { Button("Done") { dismiss() } }
                .onAppear {
                    let audio = AVAudioSession.sharedInstance()
                    try? audio.setCategory(.playback, mode: .moviePlayback)
                    try? audio.setActive(true)
                    player.play()
                }
                .onDisappear {
                    player.pause()
                    try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
                }
        }
    }
}

@main
struct VoiceLab: App {
    @Environment(\.scenePhase) var phase
    @StateObject private var call = Call()
    private struct Demo: Identifiable {
        let title: String
        let url: URL
        var id: URL { url }
    }
    private let demos: [Demo] = [
        ("Original", "InterruptionDemo"),
        ("Miles", "InterruptionDemoMiles")
    ].compactMap { title, name in
        Bundle.main.url(forResource: name, withExtension: "mp4").map { Demo(title: title, url: $0) }
    }
    @State private var selectedDemo: Demo?

    var body: some Scene {
        WindowGroup {
            let state = call.state
            VStack(alignment: .leading, spacing: 20) {
                Text("VOICE LAB   /   FULL DUPLEX").font(.caption.bold()).foregroundStyle(.mint)
                Text(state.status ?? "Ready").font(.largeTitle.bold())
                if (state.enrollment ?? 0) < 1 {
                    Text("Read aloud alone, then pause").foregroundStyle(.secondary)
                    Text("I am setting up my voice today. I like to ask questions about the world and learn how things work.").font(.title3)
                    ProgressView(value: state.enrollment ?? 0)
                }
                if !call.running {
                    if !demos.isEmpty {
                        Menu {
                            ForEach(demos) { demo in
                                Button(demo.title) { selectedDemo = demo }
                            }
                        } label: {
                            Label("Watch demo", systemImage: "play.circle.fill")
                        }
                        .sheet(item: $selectedDemo) { demo in DemoPlayer(url: demo.url) }
                    }
                    Text("Voice match threshold   \(call.threshold, specifier: "%.2f")")
                    Slider(value: $call.threshold, in: 0.25...0.9, step: 0.05)
                }
                ScrollView {
                    VStack(alignment: .leading, spacing: 12) {
                        Text(state.transcript ?? "").foregroundStyle(.secondary)
                        Text(state.caption_notice ?? "").foregroundStyle(.mint)
                        Text(state.answer ?? "").font(.title3)
                        if let error = state.error { Text(error).foregroundStyle(.orange) }
                    }.frame(maxWidth: .infinity, alignment: .leading)
                }
                HStack {
                    Text("Stops  \(state.interruptions ?? 0)")
                    Spacer()
                    if let score = state.similarity { Text("Match  \(score, specifier: "%.2f")") }
                }.monospacedDigit()
                Button { if call.running { call.end() } else { call.start() } } label: {
                    Text(call.running ? "End conversation" : "Talk · Enroll voice")
                        .bold().frame(maxWidth: .infinity).padding(.vertical, 10)
                }.buttonStyle(.borderedProminent).tint(call.running ? .orange : .mint).foregroundStyle(.black)
            }.padding(24).preferredColorScheme(.dark).tint(.mint)
                .onChange(of: phase) { _, next in if next == .background { call.end() } }
        }
    }
}
