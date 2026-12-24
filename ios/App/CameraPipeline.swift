import AVFoundation
import GoataCore
import MediaPipeTasksVision
import UIKit

/// One analysed camera frame, before levelling. Nil arrays mean no person was found.
struct PoseResult: Sendable {
    let t: Double  // seconds since the first camera frame
    let hostTime: Double  // the same moment on the host clock, which Core Motion uses
    let imageUp: ImageUp  // how the image was turned when MediaPipe saw it
    let aspect: Double  // width / height of the image MediaPipe saw
    let world: [SIMD3<Double>]?
    let image: [SIMD2<Double>]?
    let visibility: [Double]?
}

/// Back camera to MediaPipe pose. Frames stay in memory and are never saved.
/// `@unchecked Sendable`: every private stored property is used on `queue` only.
final class CameraPipeline: NSObject, ObservableObject, @unchecked Sendable {
    /// The latest frame's image landmarks, hidden points as NaN; nil if no person was found.
    @MainActor @Published private(set) var landmarks: [SIMD2<Double>]?
    /// Results per second over the last 2 s, as `Track.fps` counts them; 0 until there is 1 s of them.
    @MainActor @Published private(set) var poseRate = 0.0
    @MainActor @Published private(set) var problem: String?
    @MainActor @Published private(set) var isRunning = false
    @MainActor @Published private(set) var orientation = AVCaptureVideoOrientation.portrait

    /// Called for every analysed frame, in time order, on one background queue. A frame MediaPipe
    /// skipped because it was busy is not reported. Set it before `start()`.
    var onResult: (@Sendable (PoseResult) -> Void)?
    /// Called on the same queue when the camera stops, the image turns or results stop for a while.
    /// No frame from before the call is reported after it, except when results come back after a gap:
    /// frames MediaPipe already had then belong to the next walk. Set it before `start()`.
    var onStop: (@Sendable () -> Void)?

    let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "camera-pipeline")
    // startRunning blocks, so it stays off the main thread and off the frame queue.
    private let sessionQueue = DispatchQueue(label: "camera-session")
    private let output = AVCaptureVideoDataOutput()

    private var imageUp = ImageUp.deviceTop
    // Times are host clock seconds, except in `recent`.
    private var firstFrame: Double?
    private var staleUntil = -Double.infinity  // frames taken up to here are ignored
    private var running = false
    private var failed = false  // the camera stopped with an error
    private var landmarker: PoseLandmarker?
    private var delegates: [Delegate] = [.gpu, .cpu]  // still worth trying, best first
    private var delegateError: (any Error)?
    private var lastMs = -1
    private var pending: [(ms: Int, time: Double, imageUp: ImageUp, aspect: Double)] = []
    private var recent: [Double] = []  // the last 2 s of results, in seconds since the first frame

    /// The camera image as the preview shows it.
    @MainActor var imageSize: CGSize {
        orientation == .portrait || orientation == .portraitUpsideDown
            ? CGSize(width: 720, height: 1280) : CGSize(width: 1280, height: 720)
    }

    func start() {
        AVCaptureDevice.requestAccess(for: .video) { granted in
            guard granted else {
                return self.report(
                    "Camera access is off. Turn it on in Settings, under Privacy & Security, Camera.")
            }
            self.queue.async { self.configure() }
        }
    }

    private func configure() {
        guard
            let camera = AVCaptureDevice.default(
                .builtInWideAngleCamera, for: .video, position: .back),
            let input = try? AVCaptureDeviceInput(device: camera),
            session.canAddInput(input), session.canAddOutput(output)
        else { return report("The back camera isn't available.") }

        output.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ]
        output.setSampleBufferDelegate(self, queue: queue)
        session.beginConfiguration()
        session.addInput(input)
        session.addOutput(output)
        session.sessionPreset = .hd1280x720
        session.commitConfiguration()
        if (try? camera.lockForConfiguration()) != nil {
            // Without a maximum, dim light lowers the frame rate.
            camera.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 30)
            camera.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: 30)
            camera.unlockForConfiguration()
        }
        turn(to: .portrait)
        DispatchQueue.main.async { self.followInterface() }
        observeInterruptions()
        startSession()
    }

    private func startSession() {
        sessionQueue.async {
            self.session.startRunning()
            self.queue.async {
                if self.session.isInterrupted {
                    self.pause("The camera is paused.")
                } else if !self.failed {
                    self.resume()
                }
            }
        }
    }

    private func observeInterruptions() {
        let center = NotificationCenter.default
        center.addObserver(
            forName: AVCaptureSession.wasInterruptedNotification, object: session, queue: nil
        ) { [weak self] _ in
            guard let self else { return }
            queue.async { self.interrupt() }
        }
        center.addObserver(
            forName: AVCaptureSession.interruptionEndedNotification, object: session, queue: nil
        ) { [weak self] _ in
            guard let self else { return }
            queue.async {
                guard !self.failed, !self.session.isInterrupted else { return }
                self.resume()
            }
        }
        center.addObserver(
            forName: AVCaptureSession.runtimeErrorNotification, object: session, queue: nil
        ) { [weak self] note in
            guard let self else { return }
            let error = note.userInfo?[AVCaptureSessionErrorKey] as? AVError
            if error?.code == .mediaServicesWereReset {
                queue.async {
                    self.failed = false
                    self.pause("The camera is paused.")
                }
                startSession()
            } else {
                queue.async {
                    self.failed = true
                    self.pause("The camera stopped. Close the app and open it again.")
                }
            }
        }
    }

    /// Ends the walk, then calls `done`. iOS itself stops the camera in the background.
    func enterBackground(then done: @escaping @Sendable () -> Void) {
        queue.async {
            self.interrupt()
            done()
        }
    }

    private func interrupt() {
        // Otherwise it is stopped already, and its message must stay.
        if running { pause("The camera is paused.") }
    }

    private func pause(_ message: String) {
        // iOS stops GPU work in the background, which can break a running landmarker.
        landmarker = nil
        delegates = [.gpu, .cpu]
        cut()
        setRunning(false)
        report(message)
    }

    private func resume() {
        guard !running else { return }
        failed = false
        staleUntil = now()
        setRunning(true)
        report(nil)
    }

    private func setRunning(_ value: Bool) {
        running = value
        DispatchQueue.main.async { self.isRunning = value }
    }

    /// Ends the walk. Frames taken before now, and results still on their way, are ignored.
    private func cut() {
        staleUntil = now()
        pending.removeAll()
        recent.removeAll()
        onStop?()
    }

    private func now() -> Double { CMClockGetTime(CMClockGetHostTimeClock()).seconds }

    /// The camera hands over upright images, so landmarks need no turning.
    private func turn(to orientation: AVCaptureVideoOrientation) {
        output.connection(with: .video)?.videoOrientation = orientation
        imageUp =
            switch orientation {
            case .portraitUpsideDown: .deviceBottom
            case .landscapeLeft: .deviceLeft
            case .landscapeRight: .deviceRight  // the device's top is on the left
            default: .deviceTop
            }
        cut()
    }

    @MainActor private func followInterface() {
        // Both enums give the four orientations the same raw values.
        guard let scene = UIApplication.shared.connectedScenes.first as? UIWindowScene,
            let current = AVCaptureVideoOrientation(rawValue: scene.interfaceOrientation.rawValue),
            current != orientation
        else { return }
        orientation = current
        queue.async { self.turn(to: current) }
    }

    private func makeLandmarker() -> PoseLandmarker? {
        while let delegate = delegates.first {
            let options = PoseLandmarkerOptions(
                baseOptions: BaseOptions(
                    modelAssetPath: Bundle.main.path(
                        forResource: "pose_landmarker_full", ofType: "task") ?? "",
                    delegate: delegate),
                runningMode: .liveStream,
                numPoses: 1,
                liveStreamResultHandler: { [weak self] result, ms in
                    // After a failure the next detectAsync throws, and is handled there.
                    guard let self, case .success(let poses) = result else { return }
                    queue.async { self.deliver(poses, ms: ms) }
                })
            do {
                landmarker = try PoseLandmarker(options: options)
                return landmarker
            } catch {
                delegates.removeFirst()
                delegateError = error
            }
        }
        report("Pose tracking can't run on this iPhone. \(delegateError?.localizedDescription ?? "")")
        return nil
    }

    private func deliver(_ poses: PoseLandmarkerResult, ms: Int) {
        guard let index = pending.firstIndex(where: { $0.ms == ms }) else { return }
        let frame = pending[index]
        pending.removeSubrange(...index)  // results are in order: MediaPipe dropped the earlier

        var world: [SIMD3<Double>]?, image: [SIMD2<Double>]?, visibility: [Double]?
        var visible: [SIMD2<Double>]?
        if let points = poses.landmarks.first, let worldPoints = poses.worldLandmarks.first {
            world = worldPoints.map { SIMD3(Double($0.x), Double($0.y), Double($0.z)) }
            image = points.map { SIMD2(Double($0.x), Double($0.y)) }
            visibility = points.map { Double($0.visibility ?? .nan) }
            // 0.5 is the visibility `clean` asks for.
            visible = points.map {
                ($0.visibility ?? 0) >= 0.5
                    ? SIMD2(Double($0.x), Double($0.y)) : SIMD2(repeating: .nan)
            }
        }
        let t = frame.time - (firstFrame ?? frame.time)
        if isResultGap(after: recent, at: t) {
            // Not `cut()`: the frames already with MediaPipe belong to the next walk.
            recent.removeAll()
            onStop?()
        }
        onResult?(
            PoseResult(
                t: t, hostTime: frame.time,
                imageUp: frame.imageUp, aspect: frame.aspect,
                world: world, image: image, visibility: visibility))

        recent.append(t)
        recent.removeAll { $0 <= t - 2 }
        publish(visible, rate: t - recent[0] >= 1 ? medianRate(recent) : 0)
    }

    private func publish(_ landmarks: [SIMD2<Double>]?, rate: Double) {
        DispatchQueue.main.async {
            self.landmarks = landmarks
            self.poseRate = rate
        }
    }

    private func report(_ message: String?) {
        DispatchQueue.main.async {
            guard self.problem != message else { return }
            self.problem = message
            guard message != nil else { return }
            self.landmarks = nil
            self.poseRate = 0
        }
    }
}

extension CameraPipeline: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(
        _ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        DispatchQueue.main.async { self.followInterface() }
        let hostClock = CMClockGetHostTimeClock()
        let time = CMSyncConvertTime(
            sampleBuffer.presentationTimeStamp, from: session.masterClock ?? hostClock,
            to: hostClock
        ).seconds
        guard time.isFinite else { return }
        let first = firstFrame ?? time
        firstFrame = first
        // One taken a second after the camera stopped shows that it runs again, even if iOS
        // never said so.
        if !running, time > staleUntil + 1 { resume() }
        // `deliver` sees a gap only once results return. They may not.
        if let newest = recent.last, time - first - newest > 2 {
            cut()
            publish(nil, rate: 0)
        }
        // Frames queued when the camera stopped are stale, and so are those taken before a turn:
        // they may still have the old orientation.
        guard running, time > staleUntil,
            let pixels = sampleBuffer.imageBuffer,
            let image = try? MPImage(sampleBuffer: sampleBuffer),
            let landmarker = landmarker ?? makeLandmarker()
        else { return }
        lastMs = max(Int((time * 1000).rounded()), lastMs + 1)
        // The buffer arrives already turned upright, so its own size is the picture's shape.
        let aspect = Double(CVPixelBufferGetWidth(pixels)) / Double(CVPixelBufferGetHeight(pixels))
        pending.append((lastMs, time, imageUp, aspect))
        if pending.count > 300 { pending.removeFirst() }  // 10 s without a result
        do {
            try landmarker.detectAsync(image: image, timestampInMilliseconds: lastMs)
        } catch {
            self.landmarker = nil
            delegates.removeFirst()
            delegateError = error
            cut()  // building the next landmarker leaves a hole
        }
    }
}
