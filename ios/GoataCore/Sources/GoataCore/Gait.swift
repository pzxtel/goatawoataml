import Foundation

public struct BodyFrame {
    public var forward: [SIMD3<Double>]  // F horizontal unit vectors, or zero in flatten's
    public var left: [SIMD3<Double>]  // F horizontal unit vectors, or zero in flatten's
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
private func eventFrames(_ signal: [Double], distance: Double, prominence: Double) -> [Int] {
    // Only genuine local peaks compete for spacing. Filling gaps in the
    // original signal would create artificial peaks at dropout boundaries.
    var candidates = [Double](repeating: -.infinity, count: signal.count)
    var from = 0
    while let start = signal[from...].firstIndex(where: \.isFinite) {
        let stop = signal[start...].firstIndex { !$0.isFinite } ?? signal.count
        for peak in findPeaks(Array(signal[start..<stop]), prominence: prominence) {
            candidates[start + peak] = signal[start + peak]
        }
        from = stop
    }
    return findPeaks(candidates, distance: distance)
}

/// Keep the contacts around which the walker nears, recedes or crosses the picture.
private func travelling(_ track: Track, _ contacts: [Contact]) -> [Contact] {
    func distance(_ v: SIMD2<Double>) -> Double { (v * v).sum().squareRoot() }
    let shape = SIMD2(track.aspect, 1)
    let hipsAndTrunk = track.image.map { p in
        let hips = (shape * p[Landmark.leftHip] + shape * p[Landmark.rightHip]) / 2
        let shoulders =
            (shape * p[Landmark.leftShoulder] + shape * p[Landmark.rightShoulder]) / 2
        return SIMD3(hips.x, hips.y, distance(shoulders - hips))
    }
    // The contact's own frame is never missing, so neither average is empty.
    func mean(_ frames: [Int]) -> SIMD3<Double> {
        var sum = SIMD3<Double>.zero, count = sum
        for f in frames {
            let value = hipsAndTrunk[f]
            for k in 0..<3 where !value[k].isNaN {
                sum[k] += value[k]
                count[k] += 1
            }
        }
        return sum / count
    }
    return contacts.filter { contact in
        // Averages over the second before and the second after: jitter cancels out in them.
        let before = mean(track.t.indices.filter { (-1...0).contains(track.t[$0] - contact.t) })
        let after = mean(track.t.indices.filter { (0...1).contains(track.t[$0] - contact.t) })
        let least = min(before.z, after.z)
        let moved = distance([after.x - before.x, after.y - before.y])
        return max(before.z, after.z) >= 1.03 * least || moved >= 0.15 * least
    }
}

/// Find contacts (peaks) and toe-offs (troughs) in the track and axes of `flatten`.
///
/// Side and diagonal frames read how far each ankle is ahead of mid-hip; front and back
/// frames read how much lower in the picture it is than the other ankle. A contact counts
/// only while the walker travels: the jitter of a person standing still looks like steps.
public func detectEvents(_ track: Track, _ body: BodyFrame) -> GaitEvents {
    var events = GaitEvents(contacts: [], toeOffs: [])
    guard track.count >= 3 else { return events }

    let distance = Double.maximum(1, framesFor(seconds: 0.6, fps: track.fps))
    for (foot, ankle, other) in [
        (Foot.left, Landmark.leftAnkle, Landmark.rightAnkle),
        (.right, Landmark.rightAnkle, Landmark.leftAnkle),
    ] {
        let ahead = zip(track.world, body.forward).map { points, forward in
            forward.x != 0 ? points[ankle].x * forward.x : .nan
        }
        let lower = zip(track.world, body.left).map { points, left in
            left.x != 0 ? (points[ankle].y - points[other].y) * left.x : .nan
        }
        func found(_ values: [Double], _ prominence: Double) -> [Contact] {
            eventFrames(values, distance: distance, prominence: prominence).map {
                Contact(frame: $0, foot: foot, t: track.t[$0])
            }
        }
        for (signal, prominence) in [(ahead, 0.15), (lower, 0.03)] {
            events.contacts += found(signal, prominence)
            events.toeOffs += found(signal.map { -$0 }, prominence)
        }
    }

    events.contacts = travelling(track, events.contacts)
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
