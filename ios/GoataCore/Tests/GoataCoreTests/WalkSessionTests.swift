import Foundation
import XCTest
import GoataCore

final class WalkSessionTests: XCTestCase {
    private let down = SIMD3<Double>(0, 1, 0)

    private func table() throws -> LawTable {
        try LawTable.load(Fixtures.golden.appendingPathComponent("laws.json"))
    }

    /// The track's frames as the app would send them: a frame with nothing in it has no person.
    private func frames(_ track: Track, gravity: SIMD3<Double>? = [0, 1, 0]) -> [PoseFrame] {
        track.t.indices.map { f in
            let empty = track.visibility[f].allSatisfy(\.isNaN)
            return PoseFrame(
                t: track.t[f], world: empty ? nil : track.world[f],
                image: empty ? nil : track.image[f],
                visibility: empty ? nil : track.visibility[f], gravity: gravity, aspect: track.aspect)
        }
    }

    private func still30(_ range: Range<Int>) -> [PoseFrame] {
        frames(still(range.map { Double($0) / 30 }))
    }

    /// `aspect` is the walk's own; `still` walks have none.
    private func empty(_ t: Double, aspect: Double = .nan) -> PoseFrame {
        PoseFrame(t: t, world: nil, image: nil, visibility: nil, gravity: down, aspect: aspect)
    }

    /// The walks of each `.finished` event.
    private func finished(_ events: [SessionEvent]) -> [[FinishedWalk]] {
        events.compactMap { if case .finished(let walks) = $0 { walks } else { nil } }
    }

    private func assertSame(
        _ a: WalkScores, _ b: WalkScores, _ message: String = "", line: UInt = #line
    ) {
        XCTAssertEqual(a.laws, b.laws, message, line: line)
        XCTAssertEqual(a.overall, b.overall, message, line: line)
        XCTAssertEqual(a.overallLaws, b.overallLaws, message, line: line)
        XCTAssertEqual(a.nContacts, b.nContacts, message, line: line)
        XCTAssertEqual(a.viewsSeen, b.viewsSeen, message, line: line)
    }

    func testSessionMatchesCleanOnRawFixtures() throws {
        let table = try table()
        let cases = try Fixtures.rawCases()
        XCTAssertFalse(cases.isEmpty)
        for c in cases {
            let session = WalkSession(table: table)
            var events = frames(c.raw).flatMap(session.add)
            // 0.3 s from the first empty frame, so that slow fixtures pass the gap limit too.
            let last = c.raw.t[c.raw.count - 1]
            for k in 1...(1 + Int((0.3 * c.raw.fps).rounded(.up))) {
                events += session.add(empty(last + Double(k) / c.raw.fps, aspect: c.raw.aspect))
            }
            let walks = finished(events).flatMap { $0 }
            let level = c.pieces.map { piece in  // the frames' gravity says the camera was level
                var piece = piece
                piece.roll = piece.roll.map { _ in 0 }
                return piece
            }
            XCTAssertNil(Fixtures.firstDifference(walks.map(\.track), level), c.name)
            for walk in walks {
                assertSame(walk.scores, scoreWalk(walk.track, table: table), c.name)
            }
            XCTAssertTrue(session.finish().isEmpty, c.name)
        }
    }

    func testReadoutsAtMostOncePerInterval() throws {
        let session = WalkSession(table: try table())
        var readouts: [(t: Double, scores: WalkScores?)] = []
        for frame in still30(0..<180) {
            for case .readout(let scores) in session.add(frame) { readouts.append((frame.t, scores)) }
        }
        XCTAssertEqual(readouts.map(\.t), [1, 2, 3, 4, 5])
        XCTAssertEqual(readouts.map { $0.scores == nil }, [true, false, false, false, false])
    }

    func testMissingGravityMeansMissingFrame() throws {
        let table = try table()
        for blank in [
            { (f: PoseFrame) in self.empty(f.t, aspect: f.aspect) },
            {
                PoseFrame(
                    t: $0.t, world: $0.world, image: $0.image, visibility: $0.visibility,
                    gravity: nil, aspect: $0.aspect)
            },
        ] {
            let session = WalkSession(table: table)
            var events: [SessionEvent] = []
            for (f, frame) in still30(0..<200).enumerated() {
                // Leading, a bridged gap of 5 frames, then one too long from frame 90.
                let missing = f < 10 || (40..<45).contains(f) || f >= 90
                events += session.add(missing ? blank(frame) : frame)
            }
            let walks = finished(events)
            XCTAssertEqual(walks.map(\.count), [1])
            XCTAssertEqual(walks[0][0].track.t, (10..<90).map { Double($0) / 30 })
        }
    }

    func testUnusableFrameCountsAsMissing() throws {
        let good = still30(0..<1)[0]
        let (w, i, v) = (good.world!, good.image!, good.visibility!)
        let bad: [([SIMD3<Double>], [SIMD2<Double>]?, [Double], SIMD3<Double>)] = [
            (Array(w.dropLast()), i, v, down), (w, Array(i.dropLast()), v, down),
            (w, i, v + [1], down), (w, [], v, down), (w, nil, v, down),
            (w, i, v, .zero), (w, i, v, [0, .nan, 0]), (w, i, v, [.infinity, 1, 0]),
        ]
        for (k, (world, image, visibility, gravity)) in bad.enumerated() {
            let session = WalkSession(table: try table())
            let events = (0..<100).flatMap { f in
                session.add(f < 70 ? still30(f..<f + 1)[0] : PoseFrame(
                    t: Double(f) / 30, world: world, image: image, visibility: visibility,
                    gravity: gravity, aspect: good.aspect))
            }
            XCTAssertEqual(finished(events).map { $0.map(\.track.count) }, [[70]], "case \(k)")
        }
    }

    // An invalid camera timestamp is NaN; such a frame has no place in the walk.
    func testFrameWithoutATimeIsIgnored() throws {
        let session = WalkSession(table: try table())
        for t in [Double.nan, .infinity] {
            XCTAssertTrue(session.add(frames(still([t]))[0]).isEmpty)
        }
        XCTAssertTrue(session.finish().isEmpty)
        let walk = still30(0..<90)
        for frame in walk {
            _ = session.add(frame)
            _ = session.add(frames(still([.nan]))[0])
        }
        XCTAssertEqual(session.finish().map(\.track.t), [walk.map(\.t)])
    }

    func testFinishFlushesOpenWalk() throws {
        let session = WalkSession(table: try table())
        XCTAssertTrue(session.finish().isEmpty)
        let walk = still30(0..<91)
        for frame in walk { XCTAssertTrue(finished(session.add(frame)).isEmpty) }
        XCTAssertEqual(session.finish().map(\.track.t), [walk.map(\.t)])
        XCTAssertTrue(session.finish().isEmpty)
    }

    func testIsTrackingWhileAWalkIsOpen() throws {
        let session = WalkSession(table: try table())
        XCTAssertFalse(session.isTracking)
        _ = session.add(empty(0))
        XCTAssertFalse(session.isTracking)
        for frame in still30(1..<30) { _ = session.add(frame) }
        XCTAssertTrue(session.isTracking)
        _ = session.add(empty(1))  // a short gap doesn't end the walk
        XCTAssertTrue(session.isTracking)
        _ = session.add(empty(1.5))
        XCTAssertFalse(session.isTracking)
        _ = session.add(frames(still([2]))[0])
        XCTAssertTrue(session.isTracking)
        _ = session.finish()
        XCTAssertFalse(session.isTracking)
    }

    func testShortWalkFinishesEmpty() throws {
        let session = WalkSession(table: try table())
        let events = (still30(0..<30) + (30..<60).map { empty(Double($0) / 30) })
            .flatMap(session.add)
        XCTAssertEqual(finished(events).map(\.count), [0])
    }

    func testTimeJumpAfterOneMissingFrameSplitsTheWalk() throws {
        let session = WalkSession(table: try table())
        for frame in still30(0..<90) { _ = session.add(frame) }
        XCTAssertTrue(finished(session.add(empty(3))).isEmpty)

        let events = session.add(frames(still([3.5]))[0])
        XCTAssertEqual(events.count, 1)  // the new walk's readout waits its own interval
        XCTAssertEqual(finished(events).map { $0.map(\.track.count) }, [[90]])

        var readouts: [Double] = []
        let next = (1..<90).map { 3.5 + Double($0) / 30 }
        for frame in frames(still(next)) {
            for case .readout in session.add(frame) { readouts.append(frame.t) }
        }
        XCTAssertEqual(readouts, [4.5, 5.5])
        XCTAssertEqual(session.finish().map(\.track.t), [[3.5] + next])
    }

    // clean() drops a missing row that shares its time with a tracked one, so the gap starts later.
    func testGapStartsAfterADuplicatedTime() throws {
        var raw = still((0..<120).map { Double($0) / 30 })
        raw.t[60] = raw.t[59]
        for f in 61..<120 { raw.t[f] = raw.t[59] + 0.02 + Double(f - 60) / 30 }
        for f in 60..<68 {  // 0.29 s from the duplicate, 0.23 s from the frame after it
            raw.visibility[f] = Array(repeating: .nan, count: Landmark.count)
        }
        XCTAssertGreaterThan(raw.t[68] - raw.t[60], 0.25)
        XCTAssertLessThan(raw.t[68] - raw.t[61], 0.25)
        let session = WalkSession(table: try table())
        XCTAssertTrue(finished(frames(raw).flatMap(session.add)).isEmpty)
        let walks = session.finish()
        XCTAssertEqual(walks.count, 1)
        XCTAssertNil(Fixtures.firstDifference(walks.map(\.track), clean(raw)))
    }

    func testTiltedWalkIsLevelledAndSurvivesItsRecord() throws {
        let table = try table()
        let raw = try XCTUnwrap(Fixtures.rawCases().first { $0.name == "raw_noisy" }).raw
        let gravity: SIMD3<Double> = [3, 8, -5]
        var tilted = raw
        // The mirrored gravity undoes the levelling that `gravity` asks for.
        tilted.world = try raw.world.map { try XCTUnwrap(level($0, gravity: [-3, 8, 5])) }
        tilted.visibility = raw.visibility.map { $0.map { $0 - 1e-9 } }  // not float32 values

        let session = WalkSession(table: table)
        for frame in frames(tilted, gravity: gravity) { _ = session.add(frame) }
        let walks = session.finish()
        XCTAssertEqual(walks.count, 1)
        let walk = walks[0]
        XCTAssertTrue(walk.scores.laws.contains { $0.score != nil })
        for (a, b) in zip(walk.track.world.joined(), clean(raw)[0].world.joined()) {
            for i in 0..<3 where !b[i].isNaN { XCTAssertEqual(a[i], b[i], accuracy: 1e-6) }
        }

        let dataset = Fixtures.temporaryFile().deletingPathExtension()
        defer { try? FileManager.default.removeItem(at: dataset) }
        let meta = newRecordMeta(track: walk.track, scores: walk.scores, table: table)
        try saveRecord(walk.track, meta, dataset: dataset)
        let back = try Track(npz: NPZ.read(dataset.appendingPathComponent(meta.id + ".npz")))
        XCTAssertNil(Fixtures.firstDifference([back], [walk.track]))
        assertSame(scoreWalk(back, table: table), walk.scores)
    }

    func testWalkKeepsThePictureShapeAndEachFramesTilt() throws {
        let tilt = (0..<90).map { Double($0) / 89 * 10 * Double.pi / 180 }
        let session = WalkSession(table: try table())
        for (f, frame) in still30(0..<90).enumerated() {
            let lost = (40..<44).contains(f)
            _ = session.add(PoseFrame(
                t: frame.t, world: lost ? nil : frame.world, image: lost ? nil : frame.image,
                visibility: lost ? nil : frame.visibility,
                gravity: lost ? nil : [sin(tilt[f]), cos(tilt[f]), 0], aspect: 720.0 / 1280))
        }
        let walks = session.finish()
        XCTAssertEqual(walks.map(\.track.count), [90])
        let track = walks[0].track
        XCTAssertEqual(track.aspect, 720.0 / 1280)
        for f in 0..<90 {
            // The lost frames lie on the straight line between their neighbours, as the tilt does.
            let accuracy = (40..<44).contains(f) ? 1e-6 : 0
            XCTAssertEqual(track.roll[f], Double(Float(tilt[f])), accuracy: accuracy, "\(f)")
        }
        let arrays = Dictionary(uniqueKeysWithValues: track.npzArrays())
        XCTAssertEqual(arrays["aspect"]?.values, [720.0 / 1280])
        XCTAssertEqual(arrays["roll"]?.dtype, .f4)
    }

    func testResultGapEndsAWalkUnlessTheRateIsLow() {
        func gap(every step: Double, count: Int = 10, of jump: Double) -> Bool {
            let times = (0..<count).map { 100 + Double($0) * step }
            return isResultGap(after: times, at: times[count - 1] + jump)
        }
        XCTAssertFalse(gap(every: 1 / 30, of: 1 / 30))
        XCTAssertFalse(gap(every: 1 / 30, of: 0.25))
        XCTAssertTrue(gap(every: 1 / 30, of: 0.26))
        XCTAssertTrue(gap(every: 1 / 30, of: 1.9))
        // A steady 3 or 2 results a second is a slow phone, not a stream of gaps.
        XCTAssertFalse(gap(every: 1 / 3, of: 1 / 3))
        XCTAssertFalse(gap(every: 0.5, count: 4, of: 1.4))
        XCTAssertTrue(gap(every: 0.5, count: 4, of: 1.6))
        // The rate isn't known yet. A gap here would end a slow phone's walk at every result.
        XCTAssertFalse(gap(every: 1, count: 1, of: 0.3))
        XCTAssertFalse(isResultGap(after: [], at: 5))
    }
}
