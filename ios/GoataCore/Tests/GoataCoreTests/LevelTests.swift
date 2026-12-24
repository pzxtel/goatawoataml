import Foundation
import XCTest
@testable import GoataCore

final class LevelTests: XCTestCase {
    private let points: [SIMD3<Double>] = [[0.1, -0.7, 0.2], [-0.3, 0.4, -0.1], [0, 0.9, 0.5]]
    private let angle = 10 * Double.pi / 180

    private func assertClose(
        _ a: SIMD3<Double>?, _ b: SIMD3<Double>, line: UInt = #line
    ) {
        guard let a else { return XCTFail("nil", line: line) }
        for i in 0..<3 { XCTAssertEqual(a[i], b[i], accuracy: 1e-12, line: line) }
    }

    private func length(_ v: SIMD3<Double>) -> Double { (v * v).sum().squareRoot() }

    func testGravityInCameraFrameAllOrientations() {
        let held: [(ImageUp, SIMD3<Double>)] = [
            (.deviceTop, [0, -1, 0]), (.deviceBottom, [0, 1, 0]),
            (.deviceLeft, [1, 0, 0]), (.deviceRight, [-1, 0, 0]),
        ]
        for (imageUp, gravity) in held {
            assertClose(gravityInCameraFrame(gravity, imageUp: imageUp), [0, 1, 0])
        }
        // Rolled 10°, so image-right has a share of gravity and its sign matters.
        let (s, c) = (sin(angle), cos(angle))
        let rolled: [(ImageUp, SIMD3<Double>)] = [
            (.deviceTop, [s, -c, 0]), (.deviceBottom, [-s, c, 0]),
            (.deviceLeft, [c, s, 0]), (.deviceRight, [-c, -s, 0]),
        ]
        for (imageUp, gravity) in rolled {
            assertClose(gravityInCameraFrame(gravity, imageUp: imageUp), [s, c, 0])
        }
        assertClose(gravityInCameraFrame([0, -c, -s], imageUp: .deviceTop), [0, c, s])
        // Screen facing the sky: the back camera looks down, along gravity.
        assertClose(gravityInCameraFrame([0, 0, -1], imageUp: .deviceTop), [0, 0, 1])
    }

    func testRollAngleTurnsThePictureUpright() {
        for degrees in [-20.0, 0, 20] {
            let r = degrees * Double.pi / 180
            let gravity: SIMD3<Double> = [sin(r), cos(r), 0]
            let roll = rollAngle(gravity)
            XCTAssertEqual(roll, r, accuracy: 1e-12)
            let (x, y) = (gravity.x, gravity.y)
            XCTAssertEqual(x * cos(roll) - y * sin(roll), 0, accuracy: 1e-12)
            XCTAssertEqual(x * sin(roll) + y * cos(roll), 1, accuracy: 1e-12)
        }
    }

    func testLevelUndoesRoll() throws {
        func roll(_ p: SIMD3<Double>) -> SIMD3<Double> {
            [cos(angle) * p.x - sin(angle) * p.y, sin(angle) * p.x + cos(angle) * p.y, p.z]
        }
        let levelled = try XCTUnwrap(level(points.map(roll), gravity: roll([0, 1, 0])))
        for (a, b) in zip(levelled, points) { assertClose(a, b) }
        XCTAssertEqual(level(points, gravity: [0, 1, 0]), points)
        XCTAssertNil(level(points, gravity: .zero))
    }

    func testLevelAddsNoTurn() {
        // Pitched down by 10°: gravity leans away from the camera, the room's forward leans up.
        let levelled = level([[0, -sin(angle), cos(angle)]], gravity: [0, cos(angle), sin(angle)])
        assertClose(levelled?[0], [0, 0, 1])
    }

    func testLevelRotatesRigidly() throws {
        let gravity: SIMD3<Double> = [3, 8, -5]
        let levelled = try XCTUnwrap(level(points + [gravity / length(gravity)], gravity: gravity))
        assertClose(levelled.last, [0, 1, 0])
        for i in points.indices {
            XCTAssertEqual(length(levelled[i]), length(points[i]), accuracy: 1e-12)
            for j in points.indices {
                XCTAssertEqual(
                    length(levelled[i] - levelled[j]), length(points[i] - points[j]),
                    accuracy: 1e-12)
            }
        }
    }

    func testLevelAntiparallelTurnsAboutX() throws {
        XCTAssertEqual(
            level(points, gravity: [0, -9.81, 0]), points.map { [$0.x, -$0.y, -$0.z] })
        // Just short of antiparallel must still land on +y.
        let gravity: SIMD3<Double> = [1e-7, -1, 0]
        assertClose(level([gravity / length(gravity)], gravity: gravity)?[0], [0, 1, 0])
    }

    func testLevelRejectsNonFiniteGravity() {
        for bad in [Double.nan, .infinity, -.infinity] {
            XCTAssertNil(level(points, gravity: [0, bad, 0]))
            XCTAssertNil(level(points, gravity: [bad, 1, 0]))
        }
    }

    func testLevelKeepsMissingPointsMissing() throws {
        let missing = SIMD3<Double>(repeating: .nan)
        for gravity: SIMD3<Double> in [[3, 8, -5], [0, 1, 0], [0, -1, 0]] {
            let levelled = try XCTUnwrap(level([points[0], missing, points[1]], gravity: gravity))
            XCTAssertTrue((0..<3).allSatisfy { levelled[1][$0].isNaN })
            XCTAssertEqual([levelled[0], levelled[2]], level([points[0], points[1]], gravity: gravity))
        }
    }

    func testGravityHistoryPicksTheNearestSample() {
        var history = GravityHistory()
        XCTAssertNil(history.gravity(at: 0))
        for k in 0...100 { history.add([0, -1, Double(k)], at: 500 + Double(k) / 100) }
        XCTAssertEqual(history.gravity(at: 500.504)?.z, 50)
        XCTAssertEqual(history.gravity(at: 500.506)?.z, 51)
        XCTAssertEqual(history.gravity(at: 501.04)?.z, 100)
        XCTAssertEqual(history.gravity(at: 499.96)?.z, 0)
        for t in [501.06, 499.94, .nan, .infinity] { XCTAssertNil(history.gravity(at: t)) }
    }

    func testGravityHistoryServesLateResultsAndForgetsOldSamples() {
        var history = GravityHistory()
        for k in 0...1000 { history.add([0, -1, Double(k)], at: Double(k) / 100) }
        XCTAssertEqual(history.gravity(at: 8.1)?.z, 810)
        XCTAssertNil(history.gravity(at: 7.9))
    }
}
