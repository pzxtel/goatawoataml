import CoreMotion
import GoataCore

/// Which way is down, from Core Motion. Readings stay in memory for 2 s and are never saved.
/// `@unchecked Sendable`: `history` is guarded by `lock`, the rest is used on the main thread.
final class Motion: @unchecked Sendable {
    private let manager = CMMotionManager()
    private let updates = OperationQueue()
    private let lock = NSLock()
    private var history = GravityHistory()

    func start() {
        updates.maxConcurrentOperationCount = 1  // keeps the readings in time order
        manager.deviceMotionUpdateInterval = 0.01
        manager.startDeviceMotionUpdates(to: updates) { [weak self] motion, _ in
            guard let self, let motion else { return }
            let gravity = motion.gravity
            lock.withLock {
                self.history.add([gravity.x, gravity.y, gravity.z], at: motion.timestamp)
            }
        }
    }

    func stop() { manager.stopDeviceMotionUpdates() }

    /// Gravity in the camera frame at host clock time `t`; nil if there is no reading near it.
    func gravity(at t: Double, imageUp: ImageUp) -> SIMD3<Double>? {
        lock.withLock { history.gravity(at: t) }.map { gravityInCameraFrame($0, imageUp: imageUp) }
    }
}
