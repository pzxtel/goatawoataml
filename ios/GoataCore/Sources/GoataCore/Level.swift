import Foundation

/// The device edge at the top of the image given to MediaPipe.
public enum ImageUp: Sendable { case deviceTop, deviceBottom, deviceLeft, deviceRight }

/// Core Motion gravity (device axes: x right, y top, z out of the screen) in the back camera's
/// world-landmark frame (x image right, y image down, z away from the camera).
public func gravityInCameraFrame(
    _ deviceGravity: SIMD3<Double>, imageUp: ImageUp
) -> SIMD3<Double> {
    let (u, r): (SIMD3<Double>, SIMD3<Double>) =
        switch imageUp {
        case .deviceTop: ([0, 1, 0], [1, 0, 0])
        case .deviceBottom: ([0, -1, 0], [-1, 0, 0])
        case .deviceLeft: ([-1, 0, 0], [0, 1, 0])
        case .deviceRight: ([1, 0, 0], [0, -1, 0])
        }
    return [(deviceGravity * r).sum(), -(deviceGravity * u).sum(), -deviceGravity.z]
}

/// Camera roll in radians from gravity in the camera frame: atan2(g.x, g.y). 0 = level.
public func rollAngle(_ gravity: SIMD3<Double>) -> Double {
    atan2(gravity.x, gravity.y)
}

/// The last 2 s of gravity readings, because a frame's pose arrives after the frame.
public struct GravityHistory: Sendable {
    private var samples: [(t: Double, gravity: SIMD3<Double>)] = []

    public init() {}

    /// Add readings in time order.
    public mutating func add(_ gravity: SIMD3<Double>, at t: Double) {
        samples.append((t, gravity))
        samples.removeAll { $0.t < t - 2 }
    }

    /// The reading nearest `t`; nil if none is within 0.05 s.
    public func gravity(at t: Double) -> SIMD3<Double>? {
        samples.min { abs($0.t - t) < abs($1.t - t) }
            .flatMap { abs($0.t - t) <= 0.05 ? $0.gravity : nil }
    }
}

/// `points` under the smallest rotation that takes `gravity` to +y: roll and pitch only.
public func level(_ points: [SIMD3<Double>], gravity: SIMD3<Double>) -> [SIMD3<Double>]? {
    let length = (gravity * gravity).sum().squareRoot()
    guard length.isFinite, length > 0 else { return nil }
    let down = gravity / length
    let cosine = down.y
    let sine = (down.x * down.x + down.z * down.z).squareRoot()
    // No unique axis when gravity already lies on the y axis.
    guard sine > 1e-12 else {
        return cosine > 0 ? points : points.map { [$0.x, -$0.y, -$0.z] }
    }
    let axis = SIMD3<Double>(-down.z, 0, down.x) / sine
    func cross(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> SIMD3<Double> {
        [a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x]
    }
    return points.map { p in
        let turned = cross(axis, p)
        return p + sine * turned + (1 - cosine) * cross(axis, turned)
    }
}
