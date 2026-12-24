/// One camera frame's pose, before levelling. A nil array means no person was found.
public struct PoseFrame: Sendable {
    public let t: Double  // seconds
    public let world: [SIMD3<Double>]?
    public let image: [SIMD2<Double>]?
    public let visibility: [Double]?
    public let gravity: SIMD3<Double>?  // in the camera frame; nil = unknown
    public let aspect: Double  // width / height of the image MediaPipe saw

    public init(
        t: Double, world: [SIMD3<Double>]?, image: [SIMD2<Double>]?, visibility: [Double]?,
        gravity: SIMD3<Double>?, aspect: Double
    ) {
        self.t = t
        self.world = world
        self.image = image
        self.visibility = visibility
        self.gravity = gravity
        self.aspect = aspect
    }
}

public struct FinishedWalk: Sendable {
    public let track: Track
    public let scores: WalkScores
}

public enum SessionEvent: Sendable {
    case readout(WalkScores?)  // nil = tracking, not enough walk yet
    case finished([FinishedWalk])  // tracking ended; empty if nothing lasted long enough
}

/// Whether results stopped for so long before `t` that the walk should end: longer than `maxGapS`
/// and than three usual intervals, so that a phone with a steady low rate still gets whole walks.
/// `times` are the recent results, oldest first; one alone gives no rate to judge by.
public func isResultGap(after times: [Double], at t: Double, maxGapS: Double = 0.25) -> Bool {
    guard times.count > 1, let last = times.last else { return false }
    let limit = max(maxGapS, 3 / medianRate(times))
    return t - last > limit + timeTolerance(from: last, to: t)
}

/// Splits live frames into walks, each what `clean` makes of the same raw skeleton.
/// Frames must come in time order: call `finish()` before their clock restarts.
/// Not thread-safe: use it from one queue only.
public final class WalkSession {
    private let table: LawTable
    private let readoutInterval, maxGapS: Double
    private var buffer = WalkSession.noFrames  // empty = no open walk
    private var lastTracked = -Double.infinity
    private var missingSince: Double?
    private var lastReadout = 0.0

    public init(table: LawTable, readoutInterval: Double = 1.0, maxGapS: Double = 0.25) {
        self.table = table
        self.readoutInterval = readoutInterval
        self.maxGapS = maxGapS
    }

    private static var noFrames: Track {
        Track(t: [], world: [], image: [], visibility: [], aspect: .nan, roll: [])
    }

    /// Whether a walk is open.
    public var isTracking: Bool { buffer.count > 0 }

    public func add(_ frame: PoseFrame) -> [SessionEvent] {
        guard frame.t.isFinite else { return [] }  // an invalid camera timestamp
        var events: [SessionEvent] = []
        if let missingSince,
            frame.t - missingSince > maxGapS + timeTolerance(from: buffer.t[0], to: frame.t)
        {
            events.append(.finished(finish()))
        }

        let opening = buffer.count == 0
        append(frame)
        if hipsTracked(buffer, frame: buffer.count - 1) {
            if opening { lastReadout = frame.t }
            lastTracked = max(lastTracked, frame.t)
            missingSince = nil
        } else if opening {
            reset()
            return events
        } else if missingSince == nil, frame.t > lastTracked {
            // `clean` drops a missing row at a tracked row's time, so no gap starts there.
            missingSince = frame.t
        }

        if frame.t - lastReadout >= readoutInterval {
            lastReadout = frame.t
            // shortcut: rescoring is O(walk length) each second, and the buffer grows by about 200 MB
            // an hour at 30 fps; cap to a trailing window if long walks lag or run out of memory
            events.append(.readout(
                clean(buffer, maxGapS: maxGapS).last.map { scoreWalk($0, table: table) }))
        }
        return events
    }

    /// Ends the open walk, if any, and returns what lasted long enough to score.
    public func finish() -> [FinishedWalk] {
        defer { reset() }
        return clean(buffer, maxGapS: maxGapS).map {
            FinishedWalk(track: $0, scores: scoreWalk($0, table: table))
        }
    }

    private func reset() {
        buffer = Self.noFrames
        lastTracked = -.infinity
        missingSince = nil
    }

    /// Buffers the frame levelled and in float32, as a record stores it; NaN if unusable.
    private func append(_ frame: PoseFrame) {
        let n = Landmark.count
        buffer.t.append(frame.t)
        buffer.aspect = frame.aspect  // turning the phone ends the walk, so one walk has one shape
        if let world = frame.world, let image = frame.image, let visibility = frame.visibility,
            world.count == n, image.count == n, visibility.count == n,
            let gravity = frame.gravity, let levelled = level(world, gravity: gravity)
        {
            buffer.world.append(levelled.map { SIMD3<Double>(SIMD3<Float>($0)) })
            buffer.image.append(image.map { SIMD2<Double>(SIMD2<Float>($0)) })
            buffer.visibility.append(visibility.map { Double(Float($0)) })
            buffer.roll.append(Double(Float(rollAngle(gravity))))
        } else {
            buffer.world.append(Array(repeating: SIMD3(repeating: .nan), count: n))
            buffer.image.append(Array(repeating: SIMD2(repeating: .nan), count: n))
            buffer.visibility.append(Array(repeating: .nan, count: n))
            buffer.roll.append(.nan)
        }
    }
}
