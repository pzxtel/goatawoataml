import Foundation

public struct BodyFrame {
    public var forward: [SIMD3<Double>]  // F horizontal unit vectors
    public var left: [SIMD3<Double>]  // F horizontal unit vectors
}

public enum Foot: String, Sendable { case left, right }

public struct Contact: Equatable {
    public let frame: Int
    public let foot: Foot
    public let t: Double
}

public struct GaitEvents {
    public var contacts: [Contact]
    public var toeOffs: [Contact]
}

/// Remove timestamp roundoff before a frame count is floored or ceiled.
func framesFor(seconds: Double, fps: Double) -> Double {
    (seconds * fps * 1e9).rounded(.toNearestOrEven) / 1e9
}

/// Whole frames in `frames`, limited to 0...most. NaN counts as 0, so broken timestamps can't trap.
private func wholeFrames(_ frames: Double, most: Int) -> Int {
    Int(Double.minimum(Double.maximum(frames, 0), Double(most)))
}

/// Project onto the ground and normalise, leaving undefined directions NaN.
public func horizontal(_ v: SIMD3<Double>) -> SIMD3<Double> {
    let flat = v - (v * up).sum() * up
    let length = (flat * flat).sum().squareRoot()
    return flat / (length > 0 ? length : .nan)
}

/// Estimate facing and left directions over a centred half-second window.
public func bodyFrame(_ track: Track) -> BodyFrame {
    let hips = track.world.map { $0[Landmark.leftHip] - $0[Landmark.rightHip] }
    let radius = wholeFrames(framesFor(seconds: 0.25, fps: track.fps), most: track.count)

    func smooth(_ axis: [SIMD3<Double>]) -> [SIMD3<Double>] {
        // A sum has the same direction as the mean of the available vectors.
        let unit = axis.map { v in
            let direction = horizontal(v)
            return direction.replacing(with: 0, where: direction .!= direction)
        }
        return unit.indices.map { f in
            var sum = unit[f]
            // Outermost pair first, as scipy adds them.
            for r in stride(from: radius, to: 0, by: -1) {
                sum += (f >= r ? unit[f - r] : .zero) + (f + r < unit.count ? unit[f + r] : .zero)
            }
            return horizontal(sum)
        }
    }

    let forward = hips.map { h in  // hips × up
        SIMD3(h.y * up.z - h.z * up.y, h.z * up.x - h.x * up.z, h.x * up.y - h.y * up.x)
    }
    return BodyFrame(forward: smooth(forward), left: smooth(hips))
}

/// Measure prominence within each visible stretch, spacing across the track.
private func eventFrames(_ signal: [Double], distance: Double) -> [Int] {
    // Only genuine local peaks compete for spacing. Filling gaps in the
    // original signal would create artificial peaks at dropout boundaries.
    var candidates = [Double](repeating: -.infinity, count: signal.count)
    var from = 0
    while let start = signal[from...].firstIndex(where: \.isFinite) {
        let stop = signal[start...].firstIndex { !$0.isFinite } ?? signal.count
        for peak in findPeaks(Array(signal[start..<stop]), prominence: 0.05) {
            candidates[start + peak] = signal[start + peak]
        }
        from = stop
    }
    return findPeaks(candidates, distance: distance)
}

/// Find Zeni peaks and troughs in each ankle's fore-aft displacement.
public func detectEvents(_ track: Track, _ body: BodyFrame) -> GaitEvents {
    var events = GaitEvents(contacts: [], toeOffs: [])
    guard track.count >= 3 else { return events }

    let distance = Double.maximum(1, framesFor(seconds: 0.4, fps: track.fps))
    for (foot, ankle) in [(Foot.left, Landmark.leftAnkle), (.right, Landmark.rightAnkle)] {
        let signal = zip(track.world, body.forward).map { points, forward in
            let midHip = (points[Landmark.leftHip] + points[Landmark.rightHip]) / 2
            return ((points[ankle] - midHip) * forward).sum()
        }
        func found(_ values: [Double]) -> [Contact] {
            eventFrames(values, distance: distance).map {
                Contact(frame: $0, foot: foot, t: track.t[$0])
            }
        }
        events.contacts += found(signal)
        events.toeOffs += found(signal.map { -$0 })
    }

    // Swift's sort is stable: left stays before right in the same frame.
    events.contacts.sort { $0.frame < $1.frame }
    events.toeOffs.sort { $0.frame < $1.frame }
    return events
}

/// Half-open stances up to the next same-foot toe-off or 0.6 s.
public func stanceSlices(
    _ events: GaitEvents, foot: Foot, nFrames: Int, fps: Double
) -> [Range<Int>] {
    let cap = wholeFrames(framesFor(seconds: 0.6, fps: fps), most: nFrames)
    let toeOffs = events.toeOffs.filter { $0.foot == foot }.map(\.frame)
    var next = 0  // both lists are in frame order
    return events.contacts.filter { $0.foot == foot }.compactMap { contact in
        let start = contact.frame
        while next < toeOffs.count, toeOffs[next] <= start { next += 1 }
        let toeOff = next < toeOffs.count ? toeOffs[next] : nFrames
        let stop = min(start + cap, nFrames, toeOff)
        return 0 <= start && start < stop ? start..<stop : nil
    }
}
