import Foundation

struct MeasureContext {
    let track: Track
    let body: BodyFrame
    let events: GaitEvents
    let frames: [Bool]  // whether each frame is in an allowed view
    let contacts: [Contact]  // the contacts in those frames

    var allowed: [Int] { frames.indices.filter { frames[$0] } }

    /// A landmark's position, with non-finite coordinates as NaN.
    func point(_ frame: Int, _ landmark: Int) -> SIMD3<Double> {
        let p = track.world[frame][landmark]
        return p.replacing(with: .nan, where: (p .== .infinity) .| (p .== -.infinity))
    }
}

/// Raw gait measurements in the walker's local frame, by law name.
let measureByLaw: [String: @Sendable (MeasureContext) -> Double?] = [
    "straight_feet": toeOutDeg,
    "narrow_base": stepWidthRatio,
    "knee_tracking": kneeValgusDeg,
    "level_columns": columnTiltDeg,
    "tail_back": trunkLeanDeg,
    "heel_away": contactPitchDeg,
    "limb_cadence": limbSyncCorr,
    "head_control": headWobbleRatio,
    "iabh": ankleDropRatio,
]

// MARK: Geometry

private struct Leg {
    let outward: Double  // sign along the left axis
    let hip, knee, ankle, heel, toe: Int

    init(_ foot: Foot) {
        switch foot {
        case .left:
            (outward, hip, knee) = (1, Landmark.leftHip, Landmark.leftKnee)
            (ankle, heel, toe) = (Landmark.leftAnkle, Landmark.leftHeel, Landmark.leftFootIndex)
        case .right:
            (outward, hip, knee) = (-1, Landmark.rightHip, Landmark.rightKnee)
            (ankle, heel, toe) = (Landmark.rightAnkle, Landmark.rightHeel, Landmark.rightFootIndex)
        }
    }
}

// Landmarks carry float32 precision. Metre-scale coordinates accumulate a few units
// of rounding error through subtraction, axis smoothing and projection.
private let roundoff = 8 * Double(Float.ulpOfOne)

private func dot(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> Double { (a * b).sum() }

private func length(_ v: SIMD3<Double>) -> Double { dot(v, v).squareRoot() }

/// Signed degrees, leaving zero-length projections undefined.
private func angle(_ y: Double, _ x: Double) -> Double {
    hypot(x, y) > roundoff ? atan2Deg(y, x) : .nan
}

/// `length` for dividing by, undefined where it is zero.
private func nonzero(_ length: Double) -> Double { length > roundoff ? length : .nan }

// MARK: Statistics

/// The samples where every signal is finite, or nil unless they are at least half of
/// all samples, including an exact tie.
private func usable(_ signals: [Double]...) -> [[Double]]? {
    let count = signals[0].count
    let valid = (0..<count).filter { i in signals.allSatisfy { $0[i].isFinite } }
    guard count > 0, 2 * valid.count >= count else { return nil }
    return signals.map { signal in valid.map { signal[$0] } }
}

private func mean(_ x: [Double]) -> Double { x.reduce(0, +) / Double(x.count) }

private func usableMean(_ x: [Double]) -> Double? { usable(x).map { mean($0[0]) } }

private func covariance(_ x: [Double], _ y: [Double]) -> Double {
    let (mx, my) = (mean(x), mean(y))
    return mean(zip(x, y).map { ($0 - mx) * ($1 - my) })
}

private func correlation(_ x: [Double], _ y: [Double]) -> Double {
    covariance(x, y) / (covariance(x, x) * covariance(y, y)).squareRoot()
}

// MARK: Measures

/// Average of both feet's means over midstance, or nil when either foot has none.
private func midstanceMean(
    _ ctx: MeasureContext, _ value: (_ frame: Int, _ leg: Leg) -> Double
) -> Double? {
    let events = GaitEvents(contacts: ctx.contacts, toeOffs: ctx.events.toeOffs)
    let means = [Foot.left, .right].compactMap { foot in
        let stances = stanceSlices(
            events, foot: foot, nFrames: ctx.track.count, fps: ctx.track.fps)
        // Middle thirds end within 0.4 s, the least time between same-foot contacts, so none overlap.
        let frames = stances.flatMap { stance in
            // Trim equal whole thirds, keeping any remainder in the centre. A turn can
            // take the middle out of view even when the contact itself was in view.
            stance.dropFirst(stance.count / 3).dropLast(stance.count / 3)
                .filter { ctx.frames[$0] }
        }
        return usableMean(frames.map { value($0, Leg(foot)) })
    }
    return means.count == 2 ? mean(means) : nil
}

private func toeOutDeg(_ ctx: MeasureContext) -> Double? {
    midstanceMean(ctx) { f, leg in
        // The horizontal axes already discard the vertical component.
        let foot = ctx.point(f, leg.toe) - ctx.point(f, leg.heel)
        return angle(leg.outward * dot(foot, ctx.body.left[f]), dot(foot, ctx.body.forward[f]))
    }
}

private func stepWidthRatio(_ ctx: MeasureContext) -> Double? {
    let frames = ctx.contacts.map(\.frame)
    let widths = frames.map { f in
        let across = ctx.point(f, Landmark.leftAnkle) - ctx.point(f, Landmark.rightAnkle)
        return abs(dot(across, ctx.body.left[f]))
    }
    let hips = frames.map { f in
        nonzero(length(ctx.point(f, Landmark.leftHip) - ctx.point(f, Landmark.rightHip)))
    }
    return usable(widths, hips).map { mean($0[0]) / mean($0[1]) }
}

private func kneeValgusDeg(_ ctx: MeasureContext) -> Double? {
    let t = ctx.track.t
    let angles = [Foot.left, .right].flatMap { foot in
        let leg = Leg(foot)
        var loading = Set<Int>()  // uneven frame times can make two windows overlap
        for contact in ctx.contacts where contact.foot == foot {
            // Keep the end exclusive even when adding the time origin
            // rounds the cutoff and its matching frame in opposite directions.
            let cutoff = contact.t + 0.15
            let stop = cutoff - 4 * Double.maximum(1, abs(cutoff)).ulp
            loading.formUnion((contact.frame..<t.count).prefix { t[$0] < stop })
        }
        return loading.sorted().filter { ctx.frames[$0] }.map { f in
            // Signed angle from hip-ankle to hip-knee in (down, medial) axes.
            let hip = ctx.point(f, leg.hip)
            let (ankle, knee) = (ctx.point(f, leg.ankle) - hip, ctx.point(f, leg.knee) - hip)
            let medial = -leg.outward * ctx.body.left[f]
            let (ax, ay) = (dot(ankle, -up), dot(ankle, medial))
            let (kx, ky) = (dot(knee, -up), dot(knee, medial))
            return angle(ax * ky - ay * kx, ax * kx + ay * ky)
        }
    }
    return usableMean(angles)
}

private func columnTiltDeg(_ ctx: MeasureContext) -> Double? {
    func roll(_ left: Int, _ right: Int) -> [Double] {
        ctx.allowed.map { f in
            let line = ctx.point(f, left) - ctx.point(f, right)
            return angle(abs(dot(line, up)), abs(dot(line, ctx.body.left[f])))
        }
    }
    return usable(
        roll(Landmark.leftShoulder, Landmark.rightShoulder),
        roll(Landmark.leftHip, Landmark.rightHip)
    ).map { max(mean($0[0]), mean($0[1])) }
}

private func trunkLeanDeg(_ ctx: MeasureContext) -> Double? {
    usableMean(ctx.allowed.map { f in
        let shoulders = ctx.point(f, Landmark.leftShoulder) + ctx.point(f, Landmark.rightShoulder)
        let hips = ctx.point(f, Landmark.leftHip) + ctx.point(f, Landmark.rightHip)
        let trunk = (shoulders - hips) / 2
        return angle(dot(trunk, ctx.body.forward[f]), dot(trunk, up))
    })
}

private func contactPitchDeg(_ ctx: MeasureContext) -> Double? {
    usableMean(ctx.contacts.map { contact in
        let (f, leg) = (contact.frame, Leg(contact.foot))
        let foot = ctx.point(f, leg.toe) - ctx.point(f, leg.heel)
        return angle(dot(foot, up), dot(foot, ctx.body.forward[f]))
    })
}

private func limbSyncCorr(_ ctx: MeasureContext) -> Double? {
    func swing(_ landmark: Int) -> [Double] {
        ctx.allowed.map { dot(ctx.point($0, landmark), ctx.body.forward[$0]) }
    }
    guard let signals = usable(
        swing(Landmark.leftWrist), swing(Landmark.rightAnkle),
        swing(Landmark.rightWrist), swing(Landmark.leftAnkle)),
        // Pearson r is undefined for a constant signal.
        signals.allSatisfy({ ($0.max() ?? 0) - ($0.min() ?? 0) > roundoff })
    else { return nil }
    return (correlation(signals[0], signals[1]) + correlation(signals[2], signals[3])) / 2
}

private func headWobbleRatio(_ ctx: MeasureContext) -> Double? {
    let frames = ctx.allowed
    let heads = frames.map {
        (ctx.point($0, Landmark.leftEar) + ctx.point($0, Landmark.rightEar)) / 2
    }
    let heights = zip(frames, heads).map { f, head in
        let ankles = ctx.point(f, Landmark.leftAnkle) + ctx.point(f, Landmark.rightAnkle)
        return nonzero(length(head - ankles / 2))
    }
    return usable(
        heads.map { dot($0, up) }, zip(frames, heads).map { dot($1, ctx.body.left[$0]) }, heights
    ).map { signals in
        let (rise, sway) = (signals[0], signals[1])
        return (covariance(rise, rise) + covariance(sway, sway)).squareRoot() / mean(signals[2])
    }
}

private func ankleDropRatio(_ ctx: MeasureContext) -> Double? {
    midstanceMean(ctx) { f, leg in
        let (heel, toe) = (ctx.point(f, leg.heel), ctx.point(f, leg.toe))
        let offset = ctx.point(f, leg.ankle) - (heel + toe) / 2
        return -leg.outward * dot(offset, ctx.body.left[f]) / nonzero(length(toe - heel))
    }
}
