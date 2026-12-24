import Foundation
import XCTest
@testable import GoataCore

/// The pose and numbers of tests/test_arrows.py.
final class ArrowsTests: XCTestCase {
    private let gravity: SIMD3<Double> = [0, 1, 0]
    private let visibility = [Double](repeating: 1, count: Landmark.count)
    private let out20: SIMD3<Double> = [sin(20 * .pi / 180), 0, -cos(20 * .pi / 180)]

    /// Facing the camera, left leg loaded. The left foot points straight ahead.
    private func pose(
        outDeg: Double = 20, kneeForward: Double = 0.06, ahead: Double = 0.10,
        otherAnkleY: Double = 0.80
    ) -> [SIMD3<Double>] {
        var p = [SIMD3<Double>](repeating: SIMD3(repeating: .nan), count: Landmark.count)
        p[Landmark.leftHip] = [0.10, 0, 0]
        p[Landmark.rightHip] = [-0.10, 0, 0]
        p[Landmark.leftAnkle] = [0.10, 0.85, -ahead]
        p[Landmark.rightAnkle] = [-0.10, otherAnkleY, 0.20]
        let share = 0.45 / 0.85
        p[Landmark.leftKnee] = [
            0.10 + kneeForward * tan(outDeg * .pi / 180), 0.45, -ahead * share - kneeForward,
        ]
        p[Landmark.rightKnee] = [-0.10, 0.40, 0.02]
        p[Landmark.leftHeel] = [0.10, 0.90, -0.05]
        p[Landmark.leftFootIndex] = [0.10, 0.90, -0.25]
        p[Landmark.rightHeel] = [-0.10, 0.80, 0.25]
        p[Landmark.rightFootIndex] = [-0.10, 0.90, 0.10]
        return p
    }

    /// The same walker with left and right swapped, so the right leg is loaded.
    private func mirrored(_ points: [SIMD3<Double>]) -> [SIMD3<Double>] {
        var out = points.map { SIMD3(-$0.x, $0.y, $0.z) }
        for (a, b) in [
            (Landmark.leftHip, Landmark.rightHip), (Landmark.leftKnee, Landmark.rightKnee),
            (Landmark.leftAnkle, Landmark.rightAnkle), (Landmark.leftHeel, Landmark.rightHeel),
            (Landmark.leftFootIndex, Landmark.rightFootIndex),
        ] { out.swapAt(a, b) }
        return out
    }

    private func legs(
        _ world: [SIMD3<Double>], visibility: [Double]? = nil, gravity: SIMD3<Double>? = nil
    ) -> [LegArrows] {
        let arrows = legArrows(
            world: world, visibility: visibility ?? self.visibility,
            gravity: gravity ?? self.gravity)
        XCTAssertEqual(arrows.map(\.foot), [.left, .right])
        return arrows
    }

    private func assertClose(
        _ a: SIMD3<Double>?, _ b: SIMD3<Double>?, line: UInt = #line
    ) {
        guard let a, let b else {
            return XCTAssertEqual(a == nil, b == nil, "only one is nil", line: line)
        }
        for i in 0..<3 { XCTAssertEqual(a[i], b[i], accuracy: 1e-9, line: line) }
    }

    func testStateFollowsTheKneeAgainstTheFoot() {
        XCTAssertEqual(legs(pose(outDeg: 20))[0].state, .outside)
        XCTAssertEqual(legs(pose(outDeg: 0))[0].state, .outside)
        XCTAssertEqual(legs(pose(outDeg: -20))[0].state, .inside)
    }

    func testRightLegStateFollowsTheKneeAgainstTheFoot() {
        XCTAssertEqual(legs(mirrored(pose(outDeg: 20)))[1].state, .outside)
        XCTAssertEqual(legs(mirrored(pose(outDeg: -20)))[1].state, .inside)
    }

    func testDirectionsAreLevelUnitVectors() {
        let leg = legs(pose())[0]
        XCTAssertNotNil(leg.toe)
        XCTAssertNotNil(leg.knee)
        assertClose(leg.toe, [0, 0, -1])
        assertClose(leg.knee, out20)
    }

    func testStraightLegHasNoKneeArrow() {
        let leg = legs(pose(kneeForward: 0.02))[0]
        XCTAssertNil(leg.knee)
        XCTAssertEqual(leg.state, .unloaded)
        XCTAssertNotNil(leg.toe)
    }

    func testLegBehindOrLiftedIsUnloaded() {
        XCTAssertEqual(legs(pose(ahead: -0.05))[0].state, .unloaded)
        let lifted = legs(pose(otherAnkleY: 0.95))[0]
        XCTAssertEqual(lifted.state, .unloaded)
        XCTAssertNotNil(lifted.knee)
    }

    func testUnseenJointsDropOnlyWhatNeedsThem() {
        var points = pose()
        points[Landmark.leftHeel] = SIMD3(repeating: .nan)
        let leg = legs(points)[0]
        XCTAssertNil(leg.toe)
        XCTAssertEqual(leg.state, .unloaded)
        XCTAssertNotNil(leg.knee)
        points = pose()
        points[Landmark.leftHip] = SIMD3(repeating: .nan)
        points[Landmark.rightHip] = SIMD3(repeating: .nan)
        XCTAssertNil(legs(points)[0].knee)
        let nothing = legs([SIMD3](repeating: SIMD3(repeating: .nan), count: Landmark.count))
        XCTAssertTrue(nothing.allSatisfy { $0.knee == nil && $0.toe == nil })
    }

    func testRolledPhoneGivesTheSameArrows() {
        let (s, c) = (sin(10 * Double.pi / 180), cos(10 * Double.pi / 180))
        func roll(_ p: SIMD3<Double>) -> SIMD3<Double> {
            [c * p.x - s * p.y, s * p.x + c * p.y, p.z]
        }
        for outDeg in [20.0, -20] {
            let level = legs(pose(outDeg: outDeg))
            let rolled = legs(pose(outDeg: outDeg).map(roll), gravity: roll(gravity))
            for (a, b) in zip(rolled, level) {
                XCTAssertEqual(a.state, b.state)
                assertClose(a.toe, b.toe)
                assertClose(a.knee, b.knee)
            }
        }
    }

    func testBarelyVisibleKneeGivesNoKneeArrow() {
        for seen in [0.4, .nan] {
            var visibility = visibility
            visibility[Landmark.leftKnee] = seen
            let leg = legs(pose(), visibility: visibility)[0]
            XCTAssertNil(leg.knee)
            XCTAssertNotNil(leg.toe)
        }
    }

    func testNoArrowsWithoutAPoseOrGravity() {
        let world = pose()
        XCTAssertEqual(legArrows(world: nil, visibility: visibility, gravity: gravity), [])
        XCTAssertEqual(legArrows(world: world, visibility: nil, gravity: gravity), [])
        XCTAssertEqual(legArrows(world: world, visibility: visibility, gravity: nil), [])
        XCTAssertEqual(legArrows(world: world, visibility: visibility, gravity: .zero), [])
        XCTAssertEqual(
            legArrows(world: Array(world.dropLast()), visibility: visibility, gravity: gravity), [])
        XCTAssertEqual(
            legArrows(world: world, visibility: Array(visibility.dropLast()), gravity: gravity), [])
    }

    func testImageStepDrawsTowardsTheCameraDownwardsAtHalfSize() {
        XCTAssertEqual(imageStep([0, 0, -1]), [0, 0.5])
        XCTAssertEqual(imageStep([1, 0, 0]), [1, 0])
        XCTAssertEqual(imageStep([0, 0, 1]), [0, -0.5])
    }
}
