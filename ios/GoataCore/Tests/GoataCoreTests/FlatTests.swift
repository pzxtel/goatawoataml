import XCTest
@testable import GoataCore

final class FlatTests: XCTestCase {
    private let walks = ["goata_front", "goata_side", "rolled_back"]

    private func golden(_ name: String) throws -> Track {
        try Track(npz: NPZ.read(Fixtures.golden.appendingPathComponent(name + ".npz")))
    }

    private func flat(_ track: Track) -> (track: Track, body: BodyFrame) {
        let body = bodyFrame(track)
        return flatten(track, body, classifyViews(body))
    }

    /// Every flat coordinate of `a` is within 1e-9 of `b`'s.
    private func assertSame(_ a: Track, _ b: Track, _ message: String, line: UInt = #line) {
        let difference = zip(a.world.joined(), b.world.joined()).map { p, q in
            let d = p - q
            return (d * d).sum()
        }.max() ?? 0
        XCTAssertLessThan(difference, 1e-18, message, line: line)
        XCTAssertFalse(a.world.joined().contains { $0.x.isNaN }, message, line: line)
    }

    /// The same walk as a picture of another shape and tilt shows it.
    private func repictured(_ track: Track, aspect: Double, degrees: Double) -> Track {
        var other = track
        let r = degrees * .pi / 180
        other.aspect = aspect
        other.roll = track.roll.map { _ in r }
        for f in track.t.indices {
            let old = track.roll[f]
            other.image[f] = track.image[f].map { p in
                let x = (p.x - 0.5) * track.aspect, y = p.y - 0.5
                let (ux, uy) = (x * cos(old) - y * sin(old), x * sin(old) + y * cos(old))
                return SIMD2(
                    (ux * cos(r) + uy * sin(r)) / aspect + 0.5, uy * cos(r) - ux * sin(r) + 0.5)
            }
        }
        return other
    }

    func testAxes() throws {
        for (name, left, forward) in [
            ("goata_front", 1.0, 0.0), ("rolled_back", -1, 0), ("goata_side", 0, 1),
        ] {
            let body = flat(try golden(name)).body
            XCTAssertTrue(body.left.allSatisfy { $0 == [left, 0, 0] }, name)
            XCTAssertTrue(body.forward.allSatisfy { $0 == [forward, 0, 0] }, name)
        }
        // The other side and the diagonals, which no fixture walks.
        let yaws = [270.0, 45, 225].map { $0 * .pi / 180 }
        let directions = yaws.map { SIMD3(sin($0), 0, -cos($0)) }
        let facing = BodyFrame(forward: directions, left: directions)
        let body = flatten(
            try golden("goata_front").slice(0..<3), facing, classifyViews(facing)).body
        XCTAssertEqual(body.forward, [[-1, 0, 0], [1, 0, 0], [-1, 0, 0]])
        XCTAssertEqual(body.left, Array(repeating: SIMD3<Double>.zero, count: 3))
    }

    func testShapeAndRollDoNotMatter() throws {
        for name in walks {
            let walk = try golden(name)
            let plain = flat(walk).track
            for aspect in [16.0 / 9, 9.0 / 16, 1] {
                for degrees in [0.0, 10, -10] {
                    assertSame(
                        flat(repictured(walk, aspect: aspect, degrees: degrees)).track, plain,
                        "\(name) \(aspect) \(degrees)")
                }
            }
        }
    }

    func testCentreAndScale() throws {
        for name in walks {
            var smaller = try golden(name)
            smaller.image = smaller.image.map { $0.map { 0.5 + ($0 - 0.5) / 2 } }
            for track in [try golden(name), smaller] {
                for p in flat(track).track.world {
                    let hips = (p[Landmark.leftHip] + p[Landmark.rightHip]) / 2
                    let shoulders = (p[Landmark.leftShoulder] + p[Landmark.rightShoulder]) / 2
                    let trunk = shoulders - hips
                    XCTAssertLessThan((hips * hips).sum(), 1e-18, name)
                    XCTAssertEqual((trunk * trunk).sum().squareRoot(), 0.5, accuracy: 1e-9, name)
                    XCTAssertTrue(p.allSatisfy { $0.z == 0 }, name)
                }
            }
        }
    }

    func testEachFrameUsesItsOwnTilt() throws {
        for name in walks {
            let walk = try golden(name)
            let tilted = repictured(walk, aspect: walk.aspect, degrees: 10)
            var joined = walk
            for f in (walk.count / 2)..<walk.count {
                joined.image[f] = tilted.image[f]
                joined.roll[f] = tilted.roll[f]
            }
            assertSame(flat(joined).track, flat(walk).track, name)
        }
    }

    /// Which flat points are missing.
    private func missing(_ track: Track) -> [[Bool]] {
        flat(track).track.world.map { $0.map { $0.x.isNaN && $0.y.isNaN && $0.z.isNaN } }
    }

    func testFrameWithAHiddenShoulderOrHipIsMissing() throws {
        for name in walks {
            for joint in [
                Landmark.leftHip, Landmark.rightHip, Landmark.leftShoulder, Landmark.rightShoulder,
            ] {
                var track = try golden(name)
                for f in 10...20 { track.image[f][joint] = SIMD2(repeating: .nan) }
                let expected = track.t.indices.map {
                    Array(repeating: (10...20).contains($0), count: Landmark.count)
                }
                XCTAssertEqual(missing(track), expected, "\(name) \(joint)")
            }
        }
    }

    func testOtherHiddenJointsStayHiddenAlone() throws {
        for name in walks {
            var track = try golden(name)
            for f in 10...20 { track.image[f][Landmark.leftAnkle] = SIMD2(repeating: .nan) }
            let expected = track.t.indices.map { f in
                (0..<Landmark.count).map { (10...20).contains(f) && $0 == Landmark.leftAnkle }
            }
            XCTAssertEqual(missing(track), expected, name)
        }
    }

    func testUnknownViewHasNoAxes() throws {
        var track = try golden("goata_front")
        for f in 30..<90 {
            for hip in [Landmark.leftHip, Landmark.rightHip] {
                track.world[f][hip] = SIMD3(repeating: .nan)
            }
        }
        let body = flat(track).body
        for axis in [body.left[60], body.forward[60]] {
            XCTAssertTrue(axis.x.isNaN && axis.y.isNaN && axis.z.isNaN)
        }
    }

    func testUnknownShapeGivesNoSkeleton() throws {
        for name in walks {
            for aspect in [Double.nan, 0, .infinity] {
                var track = try golden(name)
                track.aspect = aspect
                XCTAssertTrue(missing(track).joined().allSatisfy { $0 }, "\(name) \(aspect)")
                let events = stepEvents(track)
                XCTAssertTrue(events.contacts.isEmpty && events.toeOffs.isEmpty, name)
            }
        }
    }
}
