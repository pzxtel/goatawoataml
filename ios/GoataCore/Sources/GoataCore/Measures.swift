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
    "knee_vs_foot": kneeVsFootDeg,
    "knee_bow": kneeValgusDeg,
    "level_columns": columnTiltDeg,
    "back_chain": stackDepartureDeg,
    "heel_away": contactPitchDeg,
    "limb_cadence": limbSyncCorr,
    "head_control": headWobbleRatio,
    "ankle_collapse": ankleCollapseRatio,
]

private let minKneeBendDeg = 10.0
private let minStepsPerFoot = 2
private let trunkRangeDeg = (low: 0.0, high: 8.0)
private let thighRangeDeg = (low: -2.0, high: 10.0)

// MARK: Geometry

struct Leg {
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
let roundoff = 8 * Double(Float.ulpOfOne)

private func dot(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> Double { (a * b).sum() }

private func length(_ v: SIMD3<Double>) -> Double { dot(v, v).squareRoot() }

/// Signed degrees, leaving zero-length projections undefined.
private func angle(_ y: Double, _ x: Double) -> Double {
    hypot(x, y) > roundoff ? atan2Deg(y, x) : .nan
}

/// `length` for dividing by, undefined where it is zero.
private func nonzero(_ length: Double) -> Double { length > roundoff ? length : .nan }

/// The knee's level offset from the hip-ankle line, all NaN unless the leg is bent forward.
func kneeOffset(
    hip: SIMD3<Double>, knee: SIMD3<Double>, ankle: SIMD3<Double>, forward: SIMD3<Double>
) -> SIMD3<Double> {
    let (thigh, shank, leg) = (knee - hip, ankle - knee, ankle - hip)
    var drop = dot(leg, -up)
    drop = abs(drop) > roundoff ? drop : .nan
    let offset = thigh - leg * (dot(thigh, -up) / drop)
    let (tf, td) = (dot(thigh, forward), dot(thigh, -up))
    let (sf, sd) = (dot(shank, forward), dot(shank, -up))
    let bend = atan2Deg(tf * sd - td * sf, td * sd + tf * sf)
    return bend >= minKneeBendDeg ? offset : SIMD3(repeating: .nan)
}

/// Degrees the offset points further out than the foot, on the ground.
func turnDeg(
    _ offset: SIMD3<Double>, from foot: SIMD3<Double>, forward: SIMD3<Double>,
    left: SIMD3<Double>, outward: Double
) -> Double {
    let (ko, kf) = (outward * dot(offset, left), dot(offset, forward))
    let (fo, ff) = (outward * dot(foot, left), dot(foot, forward))
    return angle(ko * ff - kf * fo, kf * ff + ko * fo)
}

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

// MARK: Windows

/// numpy's `spacing` allowance: keeps a frame on a cutoff on the same side whatever the time origin.
private func timeTolerance(_ t: Double) -> Double { 4 * Double.maximum(1, abs(t)).ulp }

/// numpy's left `searchsorted`, which sorts NaN last.
private func firstIndex(in t: [Double], notBefore value: Double) -> Int {
    var (low, high) = (0, t.count)
    while low < high {
        let middle = (low + high) / 2
        if t[middle] < value || (value.isNaN && !t[middle].isNaN) {
            low = middle + 1
        } else {
            high = middle
        }
    }
    return low
}

/// In-view frames from `start` to `stop` seconds after a contact, ending at its toe-off.
private func window(
    _ ctx: MeasureContext, _ contact: Contact, _ start: Double, _ stop: Double
) -> [Int] {
    let bounds = [contact.t + start, contact.t + stop].map {
        firstIndex(in: ctx.track.t, notBefore: $0 - timeTolerance($0))
    }
    var end = bounds[1]
    if let toeOff = ctx.events.toeOffs.first(where: {
        $0.foot == contact.foot && $0.frame > contact.frame
    }) {
        end = min(end, toeOff.frame)
    }
    return (bounds[0]..<max(bounds[0], end)).filter { ctx.frames[$0] }
}

/// Average of each foot's readable steps (not nil), then of the two feet.
private func feetMean(_ ctx: MeasureContext, _ step: (Leg, Contact) -> Double?) -> Double? {
    let means = [Foot.left, .right].compactMap { foot -> Double? in
        let values = ctx.contacts.filter { $0.foot == foot }.compactMap { step(Leg(foot), $0) }
        return values.count >= minStepsPerFoot ? mean(values) : nil
    }
    return means.count == 2 ? mean(means) : nil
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
        // Middle thirds end within 0.4 s and a view's same-foot contacts are 0.6 s apart, so none overlap.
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
    let angles = [Foot.left, .right].flatMap { foot in
        let leg = Leg(foot)
        var loading = Set<Int>()  // a frame two windows share counts once
        for contact in ctx.contacts where contact.foot == foot {
            loading.formUnion(window(ctx, contact, 0, 0.30))
        }
        return loading.sorted().map { f in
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

private func kneeVsFootDeg(_ ctx: MeasureContext) -> Double? {
    feetMean(ctx) { leg, contact in
        let turns = window(ctx, contact, 0, 0.30).map { f in
            let (forward, left) = (ctx.body.forward[f], ctx.body.left[f])
            let offset = kneeOffset(
                hip: ctx.point(f, leg.hip), knee: ctx.point(f, leg.knee),
                ankle: ctx.point(f, leg.ankle), forward: forward)
            return turnDeg(
                offset, from: ctx.point(f, leg.toe) - ctx.point(f, leg.heel),
                forward: forward, left: left, outward: leg.outward)
        }.filter(\.isFinite)
        return turns.count >= 2 ? mean(turns) : nil
    }
}

/// The value at `dt` = 0 of the least-squares line through the readable samples.
private func fitted(_ values: [Double], _ dt: [Double]) -> Double? {
    // One point has no slope.
    guard let signals = usable(values, dt), signals[0].count >= 2 else { return nil }
    let (a, times) = (signals[0], signals[1])
    let middle = mean(times)
    let centred = times.map { $0 - middle }
    let slope = zip(centred, a).map(*).reduce(0, +) / centred.map { $0 * $0 }.reduce(0, +)
    return mean(a) - slope * middle
}

/// How far trunk or thigh leaves its range as the body passes over the foot.
private func stackDepartureDeg(_ ctx: MeasureContext) -> Double? {
    let t = ctx.track.t
    let events = GaitEvents(contacts: ctx.contacts, toeOffs: ctx.events.toeOffs)
    let steps = [Foot.left, .right].flatMap { foot in
        let leg = Leg(foot)
        return stanceSlices(events, foot: foot, nFrames: ctx.track.count, fps: ctx.track.fps)
            .map { stance -> Double in
                // Both sides must be seen in view, so a gap over the passing moment finds nothing.
                let ahead = stance.map { f in
                    let hips = ctx.point(f, Landmark.leftHip) + ctx.point(f, Landmark.rightHip)
                    return ctx.frames[f]
                        ? dot(ctx.point(f, leg.ankle) - hips / 2, ctx.body.forward[f]) : .nan
                }
                guard let passed = ahead.indices.dropFirst().first(where: {
                    ahead[$0 - 1] > roundoff && ahead[$0] <= roundoff
                }) else { return .nan }
                let after = stance.lowerBound + passed
                let before = after - 1
                let moment = t[before]
                    + ahead[passed - 1] / (ahead[passed - 1] - ahead[passed]) * (t[after] - t[before])
                // At low frame rates the pair itself can be further than 0.05 s away.
                let near = t.indices.filter {
                    $0 == before || $0 == after
                        || (abs(t[$0] - moment) <= 0.05 + timeTolerance(moment) && ctx.frames[$0])
                }
                func departure(
                    _ vertical: SIMD3<Double>, _ range: (low: Double, high: Double),
                    _ segment: (Int) -> SIMD3<Double>
                ) -> Double {
                    let angles = near.map { f in
                        let s = segment(f)
                        return angle(dot(s, ctx.body.forward[f]), dot(s, vertical))
                    }
                    guard let a = fitted(angles, near.map { t[$0] - moment }) else { return .nan }
                    return a - min(max(a, range.low), range.high)
                }
                // The trunk is measured from straight up, the thigh from straight down.
                let trunk = departure(up, trunkRangeDeg) { f in
                    let shoulders = ctx.point(f, Landmark.leftShoulder)
                        + ctx.point(f, Landmark.rightShoulder)
                    return (shoulders - ctx.point(f, Landmark.leftHip)
                        - ctx.point(f, Landmark.rightHip)) / 2
                }
                let thigh = departure(-up, thighRangeDeg) { f in
                    ctx.point(f, leg.knee) - ctx.point(f, leg.hip)
                }
                // A comparison with NaN would let a missing part pass unnoticed.
                if trunk.isNaN || thigh.isNaN { return .nan }
                return abs(thigh) > abs(trunk) ? thigh : trunk
            }
    }
    guard let steps = usable(steps)?[0] else { return nil }
    let size = mean(steps.map { abs($0) })
    return mean(steps) < 0 ? -size : size
}

/// The ankle's inward offset from the heel-toe midpoint, in foot lengths.
private func ankleInward(_ ctx: MeasureContext, _ leg: Leg, _ f: Int) -> Double {
    let (heel, toe) = (ctx.point(f, leg.heel), ctx.point(f, leg.toe))
    let offset = ctx.point(f, leg.ankle) - (heel + toe) / 2
    return -leg.outward * dot(offset, ctx.body.left[f]) / nonzero(length(toe - heel))
}

private func ankleCollapseRatio(_ ctx: MeasureContext) -> Double? {
    feetMean(ctx) { leg, contact in
        func inward(_ start: Double, _ stop: Double) -> [Double] {
            window(ctx, contact, start, stop).map { ankleInward(ctx, leg, $0) }.filter(\.isFinite)
        }
        let (landing, loaded) = (inward(0, 0.05), inward(0.15, 0.30))
        return landing.isEmpty || loaded.isEmpty ? nil : mean(loaded) - mean(landing)
    }
}
