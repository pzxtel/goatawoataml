import AVFoundation
import GoataCore
import MediaPipeTasksVision
import UIKit

/// One analysed camera frame, before levelling. Nil arrays mean no person was found.
struct PoseResult: Sendable {
    let t: Double  // seconds on the camera's clock
    let imageUp: ImageUp  // how the image was turned when MediaPipe saw it
    let world: [SIMD3<Double>]?
    let image: [SIMD2<Double>]?
    let visibility: [Double]?
}

/// Back camera to MediaPipe pose. Frames stay in memory and are never saved.
/// `@unchecked Sendable`: every private stored property is used on `queue` only.
final class CameraPipeline: NSObject, ObservableObject, @unchecked Sendable {
    /// The latest frame's image landmarks, hidden points as NaN; nil if no person was found.
    @MainActor @Published private(set) var landmarks: [SIMD2<Double>]?
    /// Results per second over the last 2 s.
    @MainActor @Published private(set) var poseRate = 0.0
    @MainActor @Published private(set) var problem: String?
    @MainActor @Published private(set) var orientation = AVCaptureVideoOrientation.portrait

    /// Called for every analysed frame, in time order, on one background queue. A frame MediaPipe
    /// skipped because it was busy is not reported. Set it before `start()`.
    var onResult: ((PoseResult) -> Void)?

    let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "camera-pipeline")
    // startRunning blocks, so it stays off the main thread and off the frame queue.
    private let sessionQueue = DispatchQueue(label: "camera-session")
    private let output = AVCaptureVideoDataOutput()

    private var imageUp = ImageUp.deviceTop
    private var turnedAt = CMTime.negativeInfinity
    private var pausedAt: CMTime?  // nil while the camera runs
    private var landmarker: PoseLandmarker?
    private var delegates: [Delegate] = [.gpu, .cpu]  // still worth trying, best first
    private var delegateError: (any Error)?
    private var lastMs = -1
    private var pending: [(ms: Int, t: Double, imageUp: ImageUp)] = []
    private var recent: [Double] = []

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
                guard self.session.isInterrupted, self.pausedAt == nil else { return }
                self.pause("The camera is paused.")
            }
        }
    }

    private func observeInterruptions() {
        let center = NotificationCenter.default
        center.addObserver(
            forName: AVCaptureSession.wasInterruptedNotification, object: session, queue: nil
        ) { [weak self] _ in
            guard let self else { return }
            queue.async { self.pause("The camera is paused.") }
        }
        center.addObserver(
            forName: AVCaptureSession.interruptionEndedNotification, object: session, queue: nil
        ) { [weak self] _ in
            guard let self else { return }
            queue.async { self.resume() }
        }
        center.addObserver(
            forName: AVCaptureSession.runtimeErrorNotification, object: session, queue: nil
        ) { [weak self] note in
            guard let self else { return }
            let error = note.userInfo?[AVCaptureSessionErrorKey] as? AVError
            if error?.code == .mediaServicesWereReset {
                queue.async { self.pause("The camera is paused.") }
                startSession()
            } else {
                queue.async {
                    self.pause("The camera stopped. Close the app and open it again.")
                }
            }
        }
    }

    private func pause(_ message: String) {
        pausedAt = now()
        resetLandmarker()
        report(message)
    }

    private func resume() {
        pausedAt = nil
        resetLandmarker()
        report(nil)
    }

    /// iOS stops GPU work in the background, which can break a running landmarker.
    private func resetLandmarker() {
        landmarker = nil
        delegates = [.gpu, .cpu]
        pending.removeAll()  // so results still on their way are ignored
        recent.removeAll()
    }

    /// The time on the clock that stamps the frames.
    private func now() -> CMTime {
        session.masterClock.map(CMClockGetTime) ?? .negativeInfinity
    }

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
        turnedAt = now()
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
        guard pausedAt == nil, let index = pending.firstIndex(where: { $0.ms == ms })
        else { return }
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
        onResult?(
            PoseResult(
                t: frame.t, imageUp: frame.imageUp, world: world, image: image,
                visibility: visibility))

        recent.append(frame.t)
        recent.removeAll { $0 <= frame.t - 2 }
        publish(
            visible, rate: recent.count > 1 ? Double(recent.count - 1) / (frame.t - recent[0]) : 0)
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
        let time = sampleBuffer.presentationTimeStamp
        guard time.seconds.isFinite else { return }
        if let pausedAt {
            // Drop frames that were queued when the camera stopped. One taken a second later shows
            // that it runs again, even if iOS never said so.
            guard time.seconds > pausedAt.seconds + 1 else { return }
            resume()
        }
        if let newest = recent.last, time.seconds - newest > 2 {
            recent.removeAll()
            publish(nil, rate: 0)
        }
        // A frame taken before the last turn may still have the old orientation.
        guard time > turnedAt,
            let image = try? MPImage(sampleBuffer: sampleBuffer),
            let landmarker = landmarker ?? makeLandmarker()
        else { return }
        lastMs = max(Int((time.seconds * 1000).rounded()), lastMs + 1)
        pending.append((lastMs, time.seconds, imageUp))
        if pending.count > 300 { pending.removeFirst() }  // 10 s without a result
        do {
            try landmarker.detectAsync(image: image, timestampInMilliseconds: lastMs)
        } catch {
            pending.removeLast()
            self.landmarker = nil
            delegates.removeFirst()
            delegateError = error
        }
    }
}
