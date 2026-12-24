import XCTest
import GoataCore

final class CleanTests: XCTestCase {
    func testCleanMatchesRawFixtures() throws {
        let cases = try Fixtures.rawCases()
        XCTAssertFalse(cases.isEmpty)
        for c in cases {
            XCTAssertNil(Fixtures.firstDifference(clean(c.raw), c.pieces), c.name)
        }
    }

    func testEmptyTrackGivesNoPieces() {
        XCTAssertTrue(clean(still([])).isEmpty)
    }

    func testHipsTrackedAgreesWithCleanOnEveryRawFrame() throws {
        var seen: Set<Bool> = []
        for c in try Fixtures.rawCases() {
            for f in 0..<c.raw.count {
                let tracked = hipsTracked(c.raw, frame: f)
                // Alone, a frame is a piece exactly when clean() doesn't count it as missing.
                let kept = !clean(c.raw.slice(f..<f + 1), minLenS: 0).isEmpty
                XCTAssertEqual(tracked, kept, "\(c.name) frame \(f)")
                seen.insert(tracked)
            }
        }
        XCTAssertEqual(seen, [true, false])
    }

    func testHipsTrackedNeedsBothHipsSeenOnImageAndFinite() {
        let good = still([0])
        XCTAssertTrue(hipsTracked(good, frame: 0))
        for hip in [Landmark.leftHip, Landmark.rightHip] {
            for visibility in [0.49, .nan, .infinity] {
                var bad = good
                bad.visibility[0][hip] = visibility
                XCTAssertFalse(hipsTracked(bad, frame: 0), "visibility \(visibility)")
            }
            for image: SIMD2<Double> in [[-0.01, 0.5], [0.5, 1.01], [.nan, 0.5]] {
                var bad = good
                bad.image[0][hip] = image
                XCTAssertFalse(hipsTracked(bad, frame: 0), "image \(image)")
            }
            for z in [Double.nan, .infinity] {
                var bad = good
                bad.world[0][hip].z = z
                XCTAssertFalse(hipsTracked(bad, frame: 0), "world z \(z)")
            }
        }
        var edge = good
        edge.visibility[0][Landmark.leftHip] = 0.5
        edge.image[0][Landmark.leftHip] = [0, 1]
        edge.visibility[0][Landmark.nose] = 0
        XCTAssertTrue(hipsTracked(edge, frame: 0))
    }

    // numpy compares float32 visibility with a float32 limit: Float(0.7) is below 0.7.
    func testVisibilityLimitIsComparedInFloat32() {
        var raw = still([0])
        raw.visibility[0] = Array(repeating: Double(Float(0.7)), count: Landmark.count)
        XCTAssertTrue(hipsTracked(raw, frame: 0, minVis: 0.7))
    }

    // numpy's running sum starts from the first value, not from +0.
    func testNegativeZeroSurvivesSmoothing() {
        let raw = still([0, 1, 2], at: [-0.0, 1, 1])
        let signs = clean(raw)[0].world.map { $0[0].x.sign }
        XCTAssertEqual(signs, [.minus, .plus, .plus])
    }

    // 15 missing frames at 60 fps are exactly 0.25 s, plus roundoff.
    func testHipGapAtMaximumDurationIsInterpolated() {
        var raw = still((0..<540).map { Double($0) / 60 })
        XCTAssertGreaterThan(raw.t[248] - raw.t[233], 0.25)
        for f in 233..<248 { raw.world[f][Landmark.leftHip].x = .nan }
        let pieces = clean(raw)
        XCTAssertEqual(pieces.map(\.t), [raw.t])
        XCTAssertTrue(pieces.allSatisfy { $0.world.allSatisfy { $0[Landmark.leftHip] == .zero } })
    }

    func testSmoothingIncludesSamplesAtBothWindowEdges() {
        for (center, edge) in [(59, 62), (62, 59)] {
            var raw = still((0..<300).map { Double($0) / 60 })
            raw.world[edge][Landmark.leftKnee].x = 0.07
            let smoothed = clean(raw)[0].world[center][Landmark.leftKnee].x
            XCTAssertEqual(smoothed, 0.01, accuracy: 1e-8, "\(center)")  // 7 samples
        }
    }

    func testCleanFillsTheTiltAcrossAShortGapOnlyWhereItIsMissing() {
        var track = still((0..<150).map { Double($0) / 30 })
        track.aspect = 16.0 / 9
        track.roll = (0..<150).map { Double(Float(0.2 * Double($0) / 149)) }
        var expected = track.roll
        for f in 40..<44 {
            track.world[f] = Array(repeating: SIMD3(repeating: .nan), count: Landmark.count)
            track.image[f] = Array(repeating: SIMD2(repeating: .nan), count: Landmark.count)
            track.visibility[f] = Array(repeating: .nan, count: Landmark.count)
        }
        for f in 40..<43 { track.roll[f] = .nan }
        track.roll[43] = 0.5  // Known, so it stays.
        expected[43] = 0.5

        let cleaned = clean(track)
        XCTAssertEqual(cleaned.count, 1)
        XCTAssertEqual(cleaned[0].count, 150)
        for (a, b) in zip(cleaned[0].roll, expected) { XCTAssertEqual(a, b, accuracy: 1e-6) }
        XCTAssertTrue(cleaned[0].roll.allSatisfy { $0 == Double(Float($0)) })
        XCTAssertEqual(cleaned[0].aspect, 16.0 / 9)
    }

    func testCleanKeepsTheTiltWithItsRows() {
        var track = still((0..<150).map { Double($0) / 30 })
        for f in 0..<track.count { track.world[f][Landmark.nose].x = sin(Double(f)) }
        track.roll = (0..<track.count).map { Double(Float(0.2 * Double($0) / 149)) }
        var order = Array(0..<track.count)
        order.swapAt(20, 30)
        order.insert(0, at: 50)
        let shuffled = Track(
            t: order.map { track.t[$0] }, world: order.map { track.world[$0] },
            image: order.map { track.image[$0] }, visibility: order.map { track.visibility[$0] },
            aspect: track.aspect, roll: order.map { track.roll[$0] })
        XCTAssertNil(Fixtures.firstDifference(clean(shuffled), clean(track)))
        XCTAssertEqual(clean(track).map(\.t), [track.t])
    }

    func testFirstDifferenceSaysWhere() {
        let a = still([0, 1], at: [0, .nan, 0])
        XCTAssertNil(Fixtures.firstDifference([a], [a]))
        var b = a
        b.world[1][5].x = -0.0
        XCTAssertTrue(
            Fixtures.firstDifference([a, b], [a, a])?.hasPrefix("piece 1 frame 1 landmark 5: world")
                ?? false)
        XCTAssertEqual(Fixtures.firstDifference([a], []), "1 pieces, expected 0")
    }
}
