import XCTest
@testable import GoataCore

final class GaitTests: XCTestCase {
    /// Someone standing still, facing the camera, ankles level with the hips fore and aft.
    /// An ankle's forward displacement is then its -z.
    private func standing(_ frames: Int, fps: Double) -> Track {
        var track = still((0..<frames).map { Double($0) / fps })
        for f in 0..<frames {
            track.world[f][Landmark.leftHip] = [0.1, 0, 0]
            track.world[f][Landmark.rightHip] = [-0.1, 0, 0]
            track.world[f][Landmark.leftAnkle] = [0.1, 0.9, 0]
            track.world[f][Landmark.rightAnkle] = [-0.1, 0.9, 0]
        }
        return track
    }

    /// The events of a still, flat walker seen side-on, for hand-made ankle peaks.
    private func events(_ track: Track) -> GaitEvents {
        let forward = Array(repeating: SIMD3<Double>(1, 0, 0), count: track.count)
        let left = Array(repeating: SIMD3<Double>.zero, count: track.count)
        return detectEvents(track, BodyFrame(forward: forward, left: left))
    }

    private func sideOn(_ frames: Int, fps: Double) -> Track {
        var track = still((0..<frames).map { Double($0) / fps })
        track.aspect = 1
        return track
    }

    func testStepsNeedAWalkerWhoTravels() throws {
        let still = try Track(
            npz: NPZ.read(Fixtures.golden.appendingPathComponent("on_the_spot.npz")))
        for (growth, drift, steps) in [
            (0.0, 0.0, 0), (0.02, 0, 0), (0.05, 0, 8), (-0.05, 0, 8), (0, 0.1, 0), (0, 0.25, 8),
        ] {
            var track = still
            for f in track.t.indices {
                let t = track.t[f], trunk = 0.5 / 4  // of the picture's height
                track.image[f] = track.image[f].map {
                    0.5 + exp(growth * (t - 2.5)) * ($0 - 0.5) + SIMD2(drift * trunk * t, 0)
                }
            }
            XCTAssertEqual(stepEvents(track).contacts.count, steps, "\(growth) \(drift)")
        }
    }

    private func assertClose(
        _ a: SIMD3<Double>, _ b: SIMD3<Double>, line: UInt = #line
    ) {
        for k in 0..<3 { XCTAssertEqual(a[k], b[k], accuracy: 1e-12, line: line) }
    }

    // Expected values are scipy 1.18's.
    func testFindPeaksMatchesScipy() {
        XCTAssertEqual(findPeaks([0,1,0,2,0,3,0]), [1,3,5])
        XCTAssertEqual(findPeaks([0,1,1,0]), [1])  // even plateau: lower middle
        XCTAssertEqual(findPeaks([0,2,2,2,0]), [2])
        XCTAssertEqual(findPeaks([3,1,2,1,3]), [2])  // edges are never peaks
        XCTAssertEqual(findPeaks([0,1,1]), [])
        XCTAssertEqual(findPeaks([0,1,0.98,1.2,0,0.04,0], prominence: 0.05), [3])
        XCTAssertEqual(findPeaks([0,0.05,0], prominence: 0.05), [1])  // the limit is inclusive
        XCTAssertEqual(findPeaks([0,5,0,4,0,6,0,1,0], distance: 3), [1,5])
        XCTAssertEqual(findPeaks([0,5,0,4,0,6,0], distance: 2.0000000001), [1,5])  // distance is ceiled
        XCTAssertEqual(
            findPeaks([-.infinity,1,-.infinity,-.infinity,2,-.infinity], distance: 2), [1,4])
        XCTAssertEqual(findPeaks([0,5,0,5,0], distance: 3), [3])  // equal heights: the later one
        for x: [Double] in [[], [1], [1, 2]] { XCTAssertEqual(findPeaks(x, distance: 1), []) }
    }

    func testEventsMatchFixtures() throws {
        struct Event: Decodable, Equatable {
            let frame: Int, foot: String
            init(_ c: Contact) { (frame, foot) = (c.frame, c.foot.rawValue) }
            init(from decoder: Decoder) throws {
                var list = try decoder.unkeyedContainer()
                frame = try list.decode(Int.self)
                foot = try list.decode(String.self)
            }
        }
        struct Expected: Decodable { let contacts: [Event], toe_offs: [Event] }
        struct RawExpected: Decodable { let pieces: [Expected] }
        func check(_ track: Track, _ expected: Expected, _ name: String) {
            let found = stepEvents(track)
            XCTAssertFalse(expected.contacts.isEmpty, name)
            XCTAssertEqual(found.contacts.map(Event.init), expected.contacts, name)
            XCTAssertEqual(found.toeOffs.map(Event.init), expected.toe_offs, name)
            for c in found.contacts + found.toeOffs { XCTAssertEqual(c.t, track.t[c.frame], name) }
        }
        for name in ["goata_front", "woata_front", "goata_side", "turning", "rolled_back"] {
            let npz = Fixtures.golden.appendingPathComponent(name + ".npz")
            check(try Track(npz: NPZ.read(npz)), try Fixtures.json(name), name)
        }
        for c in try Fixtures.rawCases() {
            let expected: RawExpected = try Fixtures.json(c.name)
            for (k, (piece, e)) in zip(c.pieces, expected.pieces).enumerated() {
                check(piece, e, "\(c.name) piece \(k)")
            }
        }
    }

    func testFramesForRemovesTimestampRoundoff() {
        XCTAssertEqual(framesFor(seconds: 0.4, fps: 30.000000000000266), 12)
        XCTAssertEqual(framesFor(seconds: 0.6, fps: 29.999999999999716), 18)
        XCTAssertEqual(framesFor(seconds: 0.6, fps: 29.97), 17.982)
        XCTAssertTrue(framesFor(seconds: 0.4, fps: .nan).isNaN)
    }

    func testHorizontalNormalisesAndMarksVerticalUndefined() {
        assertClose(horizontal([3, 7, 4]), [0.6, 0, 0.8])
        let vertical = horizontal([0, 2, 0])
        XCTAssertTrue((0..<3).allSatisfy { vertical[$0].isNaN })
    }

    func testBodyFrameCentresHalfSecondWindowAndIgnoresMissingHips() {
        var track = standing(25, fps: 10)
        for f in 6..<25 {  // walking right
            track.world[f][Landmark.leftHip] = [0, 0, 0.1]
            track.world[f][Landmark.rightHip] = [0, 0, -0.1]
        }
        for f in [5] + Array(10..<20) { track.world[f][Landmark.leftHip].x = .nan }
        let body = bodyFrame(track)
        assertClose(body.forward[0], [0, 0, -1])
        assertClose(body.left[0], [1, 0, 0])
        assertClose(body.forward[5], SIMD3(1, 0, -1) / 2.0.squareRoot())
        assertClose(body.left[4], SIMD3(3, 0, 1) / 10.0.squareRoot())
        assertClose(body.forward[24], [1, 0, 0])
        XCTAssertTrue(body.forward[15].x.isNaN && body.left[15].x.isNaN)
    }

    func testSmallAndTooClosePeaksAreIgnored() {
        var track = sideOn(16, fps: 10)
        for (f, x) in [(1, 0.6), (6, 0.3), (13, 0.12)] { track.world[f][Landmark.leftAnkle].x = x }
        XCTAssertEqual(events(track).contacts, [Contact(frame: 1, foot: .left, t: 0.1)])
    }

    func testAnkleGapsAddNoEventsAtTheirEdgesAndDoNotResetSpacing() {
        var track = sideOn(40, fps: 30)
        track.world[10][Landmark.leftAnkle].x = 0.3
        track.world[25][Landmark.leftAnkle].x = 0.6
        track.world[10][Landmark.rightAnkle].x = -0.6
        track.world[25][Landmark.rightAnkle].x = -0.3
        for foot in [Landmark.leftAnkle, Landmark.rightAnkle] {
            track.world[17][foot] = SIMD3(repeating: .nan)
        }
        let found = events(track)
        XCTAssertEqual(found.contacts, [Contact(frame: 25, foot: .left, t: track.t[25])])
        XCTAssertEqual(found.toeOffs, [Contact(frame: 10, foot: .right, t: track.t[10])])
    }

    func testPeaksExactlySixTenthsApartSurviveTimestampRoundoff() {
        var track = sideOn(540, fps: 30)
        for f in [10, 28] { track.world[f][Landmark.leftAnkle].x = 0.6 }
        XCTAssertGreaterThan(0.6 * track.fps, 18)  // roundoff that would need 19 frames
        XCTAssertEqual(events(track).contacts.map(\.frame), [10, 28])
    }

    func testStanceStopsAtSameFootToeOffTimeLimitOrTrackEnd() {
        func contact(_ frame: Int, _ foot: Foot) -> Contact {
            Contact(frame: frame, foot: foot, t: Double(frame) / 10)
        }
        let events = GaitEvents(
            contacts: [
                contact(0, .left), contact(10, .right), contact(20, .right), contact(30, .right),
            ],
            toeOffs: [
                contact(8, .right), contact(11, .left), contact(14, .right), contact(20, .right),
                contact(29, .right),
            ])
        XCTAssertEqual(
            stanceSlices(events, foot: .right, nFrames: 32, fps: 10), [10..<14, 20..<26, 30..<32])
        let open = GaitEvents(contacts: [contact(0, .left)], toeOffs: [])
        XCTAssertEqual(stanceSlices(open, foot: .left, nFrames: 100, fps: 29.97), [0..<17])
        XCTAssertEqual(
            stanceSlices(open, foot: .left, nFrames: 100, fps: 29.999999999999716), [0..<18])
        XCTAssertEqual(stanceSlices(open, foot: .right, nFrames: 100, fps: 30), [])
    }

    // Python raises on most of these; the phone must neither crash nor invent events.
    func testShortTracksAndBrokenTimesDoNotTrap() {
        for n in 0..<3 {
            let track = standing(n, fps: 30)
            XCTAssertEqual(bodyFrame(track).forward.count, n)
            XCTAssertTrue(events(track).contacts.isEmpty && events(track).toeOffs.isEmpty)
        }
        assertClose(bodyFrame(standing(1, fps: 30)).forward[0], [0, 0, -1])
        let open = GaitEvents(contacts: [Contact(frame: 0, foot: .left, t: 0)], toeOffs: [])
        for times in [[0, 0, 0, 0], [0, 1e-300, 2e-300, 3e-300], [3, 2, 1, 0], [0, .nan, 1, 2]] {
            var track = sideOn(4, fps: 30)
            track.t = times
            XCTAssertTrue(events(track).contacts.isEmpty, "\(times)")
            for s in stanceSlices(open, foot: .left, nFrames: 4, fps: track.fps) {
                XCTAssertEqual(s, 0..<4, "\(times)")
            }
        }
    }
}
