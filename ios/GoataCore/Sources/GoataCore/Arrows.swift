/// Knee and foot direction arrows for one frame.
public struct LegArrows: Equatable, Sendable {
    public enum State: Sendable { case outside, inside, unloaded }
    public let foot: Foot
    public let toe, knee: SIMD3<Double>?  // level unit vectors; knee is nil unless readable
    public let state: State
}

private func levelDirection(_ v: SIMD3<Double>) -> SIMD3<Double>? {
    let unit = horizontal(v)
    return unit.x.isFinite && unit.y.isFinite && unit.z.isFinite ? unit : nil
}

/// One live frame. Points under 0.5 visibility count as missing. Empty without a pose or gravity.
public func legArrows(
    world: [SIMD3<Double>]?, visibility: [Double]?, gravity: SIMD3<Double>?
) -> [LegArrows] {
    let n = Landmark.count
    guard let world, let visibility, let gravity, world.count == n, visibility.count == n,
        let levelled = level(world, gravity: gravity)
    else { return [] }
    // A NaN visibility fails the comparison too.
    let points = zip(levelled, visibility).map { point, seen in
        seen >= 0.5
            ? point.replacing(with: .nan, where: (point .== .infinity) .| (point .== -.infinity))
            : SIMD3(repeating: .nan)
    }
    let body = bodyFrame(
        Track(
            t: [0], world: [points], image: [Array(repeating: .zero, count: n)],
            visibility: [visibility]))
    let (forward, left) = (body.forward[0], body.left[0])
    let midHip = (points[Landmark.leftHip] + points[Landmark.rightHip]) / 2

    return [(Foot.left, Foot.right), (.right, .left)].map { foot, other in
        let leg = Leg(foot)
        let ankle = points[leg.ankle]
        let toe = levelDirection(points[leg.toe] - points[leg.heel])
        let knee = levelDirection(
            kneeOffset(
                hip: points[leg.hip], knee: points[leg.knee], ankle: ankle, forward: forward))
        var state = LegArrows.State.unloaded
        // A guide from this one frame. The score uses the detected steps.
        let lower = ((points[Leg(other).ankle] - ankle) * up).sum() > roundoff
        let ahead = ((ankle - midHip) * forward).sum() > roundoff
        if lower, ahead, let toe, let knee {
            let turn = turnDeg(knee, from: toe, forward: forward, left: left, outward: leg.outward)
            state = turn >= -1e-6 ? .outside : .inside
        }
        return LegArrows(foot: foot, toe: toe, knee: knee, state: state)
    }
}

/// (x right, y down) in the picture, as if seen from above at an angle.
public func imageStep(_ direction: SIMD3<Double>) -> SIMD2<Double> {
    [direction.x, -0.5 * direction.z]
}
