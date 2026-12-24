public struct LawResult: Equatable, Sendable {
    public let name: String
    public let measurement: Double?
    public let score: Double?
    public let reason: String?  // why there is no score
}

public struct WalkScores: Sendable {
    public let laws: [LawResult]  // in law-table order
    public let overall: Double?
    public let overallLaws: [String]
    public let nContacts: Int
    public let viewsSeen: [String]

    /// A walk still too short to score.
    public static func notEnoughSteps(_ table: LawTable) -> WalkScores {
        WalkScores(
            laws: table.laws.map {
                LawResult(name: $0.name, measurement: nil, score: nil, reason: "not enough steps")
            },
            overall: nil, overallLaws: [], nContacts: 0, viewsSeen: [])
    }
}

public enum ScoringError: Error { case unknownLaw(String) }

/// Throws unless every law in the table has a measure.
public func validate(_ table: LawTable) throws {
    for law in table.laws where measureByLaw[law.name] == nil {
        throw ScoringError.unknownLaw(law.name)
    }
}

private func lawScore(_ law: LawSpec, _ measurement: Double) -> Double {
    let m = law.twoSided ? abs(measurement) : measurement
    let fraction = (m - law.woataAt) / (law.goataAt - law.woataAt)
    return 100 * min(max(fraction, 0), 1)
}

/// Whether `fps` is too low to score a walk.
public func isTooSlow(fps: Double, table: LawTable) -> Bool {
    framesFor(seconds: 1, fps: fps) < table.minFps  // NaN passes
}

public func scoreWalk(_ track: Track, table: LawTable) -> WalkScores {
    let body = bodyFrame(track)
    let views = classifyViews(body)
    let (flatTrack, flatBody) = flatten(track, body, views)
    let events = detectEvents(flatTrack, flatBody)
    let shaped = 0 < track.aspect && track.aspect < .infinity
    // A NaN time leaves no frame rate at all; Python raises there, the phone can't tell.
    let tooSlow = isTooSlow(fps: track.fps, table: table) || (track.count > 1 && track.fps.isNaN)

    /// Time spent in `allowed` views. Each frame lasts until the next timestamp, so the
    /// final one adds nothing.
    func seconds(in allowed: [String]) -> Double {
        views.indices.dropLast().reduce(0) { sum, f in
            allowed.contains(views[f]) ? sum + (track.t[f + 1] - track.t[f]) : sum
        }
    }
    // Inclusive cutoffs allow roundoff from subtracting shifted timestamps.
    let latest = Double.maximum(abs(track.t.first ?? 0), abs(track.t.last ?? 0))
    let tolerance = 4 * Double.maximum(1, latest).ulp

    func score(_ law: LawSpec) -> LawResult {
        func cantTell(_ reason: String) -> LawResult {
            LawResult(name: law.name, measurement: nil, score: nil, reason: reason)
        }
        guard shaped else { return cantTell("picture shape not saved") }
        let frames = views.map(law.views.contains)
        guard frames.contains(true) else {
            return cantTell("no " + law.views.joined(separator: "/") + " view")
        }
        guard !tooSlow else { return cantTell("frame rate too low") }
        let contacts = events.contacts.filter { frames[$0.frame] }
        let enough = law.stepBased
            ? [Foot.left, .right].allSatisfy { foot in
                contacts.filter { $0.foot == foot }.count >= table.minContactsPerFoot
            }
            : seconds(in: law.views) >= table.minFrameLawSeconds - tolerance
        guard events.contacts.count >= table.minContacts, enough else {
            return cantTell("not enough steps")
        }
        let context = MeasureContext(
            track: law.flat ? flatTrack : track, body: law.flat ? flatBody : body,
            events: events, frames: frames, contacts: contacts)
        guard let measurement = measureByLaw[law.name]?(context) else {
            return cantTell(law.missingReason)
        }
        return LawResult(
            name: law.name, measurement: measurement, score: lawScore(law, measurement),
            reason: nil)
    }

    let laws = table.laws.map(score)
    let counted = zip(table.laws, laws).compactMap { law, result in
        law.experimental
            ? nil : result.score.map { (name: law.name, weight: law.weight, score: $0) }
    }
    return WalkScores(
        laws: laws,
        overall: counted.count >= table.minOverallLaws
            ? counted.reduce(0) { $0 + $1.weight * $1.score }
                / counted.reduce(0) { $0 + $1.weight } : nil,
        overallLaws: counted.map(\.name),
        nContacts: events.contacts.count,
        viewsSeen: table.views.filter {
            seconds(in: [$0]) >= table.minViewSeconds - tolerance
        })
}

public func lawLabel(_ score: Double?, table: LawTable) -> String {
    guard let score else { return "cant_tell" }
    return score >= table.lawGoataScore ? "goata" : "woata"
}

public func overallLabel(_ score: Double?, table: LawTable) -> String? {
    guard let score else { return nil }
    if score >= table.overallGoataScore { return "goata" }
    return score <= table.overallWoataScore ? "woata" : "borderline"
}

/// `value` as a whole number that never contradicts its label: with a cut-off at 50, 49.6 is
/// shown as 49. Nil if `value` isn't finite.
public func wholeNumber<Label: Equatable>(_ value: Double, label: (Double) -> Label) -> Int? {
    let nearest = value.rounded(.toNearestOrEven)
    guard label(nearest) != label(value) else { return Int(exactly: nearest) }
    return Int(exactly: value.rounded(nearest > value ? .down : .up))
}
