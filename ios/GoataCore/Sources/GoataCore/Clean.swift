import Foundation

/// A landmark in float32, like Python's arrays: world x, y, z in lanes 0-2, image x, y in lanes 4-5.
private typealias Point = SIMD8<Float>

/// Landmark `i` of a raw frame, NaN where it isn't confidently seen on the image.
private func masked(_ raw: Track, _ frame: Int, _ i: Int, _ minVis: Double) -> Point {
    let world = SIMD3<Float>(raw.world[frame][i])
    let image = SIMD2<Float>(raw.image[frame][i])
    let visibility = Float(raw.visibility[frame][i])
    // MediaPipe can predict confident 3D landmarks beyond the image boundaries.
    let visible = visibility.isFinite && visibility >= Float(minVis)
        && (0...1).contains(image.x) && (0...1).contains(image.y)
    let tracked = visible && world.x.isFinite && world.y.isFinite && world.z.isFinite
    return Point(
        lowHalf: tracked ? SIMD4(world, 0) : SIMD4(repeating: .nan),
        highHalf: visible ? SIMD4(image.x, image.y, 0, 0) : SIMD4(repeating: .nan))
}

/// Whether `clean` counts this raw frame as tracked: both hips seen, on the image and finite.
public func hipsTracked(_ raw: Track, frame: Int, minVis: Double = 0.5) -> Bool {
    ![Landmark.leftHip, Landmark.rightHip].contains { masked(raw, frame, $0, minVis)[0].isNaN }
}

/// Centred windowed mean of each landmark over `frames`, skipping NaN and leaving it in place.
private func smooth(
    _ points: inout [Point], _ frames: Range<Int>, _ t: [Double], windowS: Double, tolerance: Double
) {
    guard windowS > 0 else { return }
    let half = windowS / 2 + tolerance
    var start = frames.lowerBound, stop = start
    let windows = frames.map { f in
        while t[start] < t[f] - half { start += 1 }
        while stop < frames.upperBound, t[stop] <= t[f] + half { stop += 1 }
        return (start - frames.lowerBound, stop - frames.lowerBound)
    }
    // Differences of running sums, as numpy does: summing each window rounds differently.
    var totals = [SIMD8<Double>](repeating: .zero, count: frames.count + 1)
    var counts = totals
    for i in 0..<Landmark.count {
        for (k, f) in frames.enumerated() {
            let point = SIMD8<Double>(points[f * Landmark.count + i])
            let missing = point .!= point
            let value = point.replacing(with: 0, where: missing)
            totals[k + 1] = k == 0 ? value : totals[k] + value  // 0 + -0 would lose the sign
            counts[k + 1] = counts[k] + SIMD8(repeating: 1).replacing(with: 0, where: missing)
        }
        for (k, f) in frames.enumerated() {
            let at = f * Landmark.count + i
            let (start, stop) = windows[k]
            let mean = (totals[stop] - totals[start]) / (counts[stop] - counts[start])
            points[at].replace(with: Point(mean), where: points[at] .== points[at])
        }
    }
}

/// Allows roundoff in inclusive comparisons of elapsed video times.
func timeTolerance(from first: Double, to last: Double) -> Double {
    4 * max(1, abs(first), abs(last)).ulp
}

/// Mask low-confidence and offscreen points, bridge brief hip gaps, and smooth.
/// Bit for bit what goata/pose.py makes of the same raw skeleton.
public func clean(
    _ raw: Track, minVis: Double = 0.5, maxGapS: Double = 0.25, smoothS: Double = 0.1,
    minLenS: Double = 2.0
) -> [Track] {
    guard raw.count > 0 else { return [] }
    let n = Landmark.count
    var rows = Array(0..<raw.count)
    var missing = rows.map { !hipsTracked(raw, frame: $0, minVis: minVis) }
    if zip(raw.t.dropFirst(), raw.t).contains(where: { $0 <= $1 }) {
        // Smoothing requires sorted times. Prefer a tracked row at each duplicate.
        let order = rows.sorted {
            (raw.t[$0], missing[$0] ? 1 : 0, $0) < (raw.t[$1], missing[$1] ? 1 : 0, $1)
        }
        rows = order.indices.filter { $0 == 0 || raw.t[order[$0]] != raw.t[order[$0 - 1]] }
            .map { order[$0] }
        missing = rows.map { missing[$0] }
    }
    let t = rows.map { raw.t[$0] }
    var roll = rows.map { raw.roll[$0] }
    var points: [Point] = []  // row × landmark, flat
    points.reserveCapacity(rows.count * n)
    for row in rows {
        for i in 0..<n { points.append(masked(raw, row, i, minVis)) }
    }

    let tolerance = timeTolerance(from: t[0], to: t[t.count - 1])
    var spans: [Range<Int>] = []
    var first = 0
    var start = 0
    while let gap = missing[start...].firstIndex(of: true) {
        let stop = missing[gap...].firstIndex(of: false) ?? t.count
        // Measure the missing run up to the first recovered frame.
        if gap > 0, stop < t.count, t[gap - 1] < t[stop], t[stop] - t[gap] <= maxGapS + tolerance {
            for f in gap..<stop {
                let weight = (t[f] - t[gap - 1]) / (t[stop] - t[gap - 1])
                for i in 0..<n {
                    let before = SIMD8<Double>(points[(gap - 1) * n + i])
                    let after = SIMD8<Double>(points[stop * n + i])
                    let estimate = Point((1 - weight) * before + weight * after)
                    let at = f * n + i
                    points[at].replace(with: estimate, where: points[at] .!= points[at])
                }
                if roll[f].isNaN {
                    roll[f] = Double(Float((1 - weight) * roll[gap - 1] + weight * roll[stop]))
                }
            }
        } else {
            spans.append(first..<gap)
            first = stop
        }
        start = stop
    }
    spans.append(first..<t.count)

    var pieces: [Track] = []
    for frames in spans {
        if frames.isEmpty || t[frames.upperBound - 1] - t[frames.lowerBound] < minLenS - tolerance {
            continue
        }
        smooth(&points, frames, t, windowS: smoothS, tolerance: tolerance)
        let cleaned = frames.map { points[$0 * n..<($0 + 1) * n] }
        pieces.append(Track(
            t: Array(t[frames]),
            world: cleaned.map { $0.map { SIMD3(Double($0[0]), Double($0[1]), Double($0[2])) } },
            image: cleaned.map { $0.map { SIMD2(Double($0[4]), Double($0[5])) } },
            visibility: rows[frames].map { raw.visibility[$0] },
            aspect: raw.aspect, roll: Array(roll[frames])))
    }
    return pieces
}
