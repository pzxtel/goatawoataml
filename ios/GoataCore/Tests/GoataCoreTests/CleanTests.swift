import XCTest
import GoataCore

final class CleanTests: XCTestCase {
    /// Every landmark at `point`, seen at the image centre with visibility 1.
    private func still(_ t: [Double], at point: SIMD3<Double> = .zero) -> Track {
        Track(
            t: t,
            world: t.map { _ in Array(repeating: point, count: Landmark.count) },
            image: t.map { _ in Array(repeating: [0.5, 0.5], count: Landmark.count) },
            visibility: t.map { _ in Array(repeating: 1, count: Landmark.count) })
    }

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
