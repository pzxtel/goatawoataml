import XCTest
@testable import GoataCore

final class ScoringTests: XCTestCase {
    private struct Expected: Decodable {
        struct Law: Decodable { let measurement, score: Double?, reason: String? }
        struct Event: Decodable { init(from decoder: Decoder) {} }
        let laws: [String: Law], overall: Double?, contacts: [Event]
    }
    private struct RawExpected: Decodable { let pieces: [Expected] }

    private let front = ["straight_feet", "narrow_base", "knee_bow", "level_columns"]
    private let side = ["back_chain", "heel_away", "limb_cadence"]
    private let feet = [
        Landmark.leftHeel, Landmark.rightHeel, Landmark.leftFootIndex, Landmark.rightFootIndex,
    ]
    private let shoulders = [Landmark.leftShoulder, Landmark.rightShoulder]
    private let knees = [Landmark.leftKnee, Landmark.rightKnee]
    private let missing = SIMD3(repeating: Double.nan)

    private func table() throws -> LawTable {
        try LawTable.load(Fixtures.golden.appendingPathComponent("laws.json"))
    }

    private func golden(_ name: String) throws -> Track {
        try Track(npz: NPZ.read(Fixtures.golden.appendingPathComponent(name + ".npz")))
    }

    private func result(_ scores: WalkScores, _ law: String) throws -> LawResult {
        try XCTUnwrap(scores.laws.first { $0.name == law })
    }

    private func assertClose(_ a: Double?, _ b: Double?, _ message: String) {
        XCTAssertEqual(a == nil, b == nil, message)
        if let a, let b { XCTAssertEqual(a, b, accuracy: 1e-6, message) }
    }

    private func check(_ track: Track, _ expected: Expected, _ name: String) throws {
        let table = try table()
        let scores = scoreWalk(track, table: table)
        XCTAssertEqual(scores.laws.map(\.name), table.laws.map(\.name), name)
        XCTAssertEqual(scores.laws.count, expected.laws.count, name)
        for law in scores.laws {
            let e = try XCTUnwrap(expected.laws[law.name])
            assertClose(law.measurement, e.measurement, "\(name) \(law.name) measurement")
            assertClose(law.score, e.score, "\(name) \(law.name) score")
            XCTAssertEqual(law.reason, e.reason, "\(name) \(law.name)")
        }
        assertClose(scores.overall, expected.overall, "\(name) overall")
        XCTAssertEqual(scores.nContacts, expected.contacts.count, name)
    }

    func testGoldenScores() throws {
        for name in [
            "goata_front", "woata_front", "goata_side", "turning", "rolled_back", "on_the_spot",
        ] {
            try check(golden(name), Fixtures.json(name), name)
        }
    }

    func testRawPieceScores() throws {
        for c in try Fixtures.rawCases() {
            let expected: RawExpected = try Fixtures.json(c.name)
            for (k, (piece, e)) in zip(c.pieces, expected.pieces).enumerated() {
                try check(piece, e, "\(c.name) piece \(k)")
            }
        }
    }

    func testRawLowFpsReasons() throws {
        let scores = scoreWalk(try golden("raw_low_fps_piece0"), table: try table())
        XCTAssertEqual(scores.laws.map(\.reason), Array(repeating: "frame rate too low", count: 10))
        XCTAssertNil(scores.overall)
    }

    func testNoPictureShapeIsCantTell() throws {
        let table = try table()
        for aspect in [Double.nan, 0, .infinity] {
            var track = try golden("goata_front")
            track.aspect = aspect
            let scores = scoreWalk(track, table: table)
            XCTAssertEqual(
                scores.laws.map(\.reason),
                Array(repeating: "picture shape not saved", count: 10), "\(aspect)")
            XCTAssertTrue(scores.laws.allSatisfy { $0.score == nil && $0.measurement == nil })
            XCTAssertNil(scores.overall)
            XCTAssertEqual(scores.nContacts, 0)
        }
    }

    func testUnknownLawIsAnError() throws {
        let json = try String(
            contentsOf: Fixtures.golden.appendingPathComponent("laws.json"), encoding: .utf8)
        let url = Fixtures.temporaryFile()
        defer { try? FileManager.default.removeItem(at: url) }
        try json.replacingOccurrences(of: "\"back_chain\"", with: "\"made_up\"")
            .write(to: url, atomically: true, encoding: .utf8)
        XCTAssertThrowsError(try LawTable.load(url)) {
            guard case ScoringError.unknownLaw("made_up") = $0 else { return XCTFail("\($0)") }
        }
    }

    func testLabels() throws {
        let table = try table()
        XCTAssertEqual(
            [50, 49.9, nil].map { lawLabel($0, table: table) }, ["goata", "woata", "cant_tell"])
        XCTAssertEqual(
            [65, 64.9, 50, 35.1, 35, nil].map { overallLabel($0, table: table) },
            ["goata", "borderline", "borderline", "borderline", "woata", nil])
    }

    func testViewBoundariesAreInclusive() {
        let cases: [(yaw: Double, view: String)] = [
            (0, "front"), (30, "front"), (30.000001, "diagonal"), (59.999999, "diagonal"),
            (60, "side"), (90, "side"), (120, "side"), (120.000001, "diagonal"),
            (149.999999, "diagonal"), (150, "back"), (180, "back"), (270, "side"), (.nan, ""),
        ]
        let forward = cases.map { SIMD3(sin($0.yaw * .pi / 180), 0, -cos($0.yaw * .pi / 180)) }
        let body = BodyFrame(forward: forward, left: forward)
        XCTAssertEqual(classifyViews(body), cases.map(\.view))
        XCTAssertEqual(yawDeg(body)[11], 90, accuracy: 1e-12)  // unsigned
    }

    /// Someone standing still and facing each yaw for that many frames, at 30 fps.
    private func facing(_ turns: [(yaw: Double, frames: Int)]) -> Track {
        let yaws = turns.flatMap { Array(repeating: $0.yaw * .pi / 180, count: $0.frames) }
        var track = still(yaws.indices.map { Double($0) / 30 })
        for (f, yaw) in yaws.enumerated() {
            track.world[f][Landmark.leftHip] = 0.1 * SIMD3(cos(yaw), 0, sin(yaw))
            track.world[f][Landmark.rightHip] = -0.1 * SIMD3(cos(yaw), 0, sin(yaw))
        }
        return track
    }

    func testViewsSeenNeedHalfASecondAndFollowTableOrder() throws {
        let table = try table()
        func seen(_ turns: [(yaw: Double, frames: Int)]) -> [String] {
            scoreWalk(facing(turns), table: table).viewsSeen
        }
        XCTAssertEqual(seen([(0, 16)]), ["front"])  // 15 intervals: exactly 0.5 s
        XCTAssertEqual(seen([(0, 15)]), [])  // the last frame adds no time
        XCTAssertEqual(seen([(45, 60), (90, 60), (180, 60), (0, 60)]), table.views)
        var late = facing([(0, 16)])
        for f in late.t.indices { late.t[f] += 0.2 }
        XCTAssertLessThan(late.duration, 0.5)  // timestamp roundoff only
        XCTAssertEqual(scoreWalk(late, table: table).viewsSeen, ["front"])
    }

    func testGatesApplyInOrder() throws {
        let table = try table()
        var track = try golden("goata_front").slice(0..<65)
        track.hide(track.t.indices, feet)
        let few = scoreWalk(track, table: table)
        XCTAssertEqual(few.nContacts, 3)
        XCTAssertEqual(try result(few, "heel_away").reason, "no side view")
        XCTAssertEqual(try result(few, "straight_feet").reason, "not enough steps")
        for f in track.t.indices { track.t[f] *= 2.1 }  // 14.3 fps
        let slow = scoreWalk(track, table: table)
        XCTAssertEqual(try result(slow, "heel_away").reason, "no side view")
        XCTAssertEqual(try result(slow, "straight_feet").reason, "frame rate too low")
    }

    func testRoundoffDoesNotTripTheFrameRateGate() throws {
        var track = try golden("goata_front")
        for f in track.t.indices { track.t[f] = 1000.1 + Double(f) / 15 }
        XCTAssertLessThan(track.fps, 15)
        XCTAssertNotNil(try result(scoreWalk(track, table: table()), "straight_feet").score)
    }

    func testStepLawsNeedTwoContactsPerFootInTheirViews() throws {
        var track = try golden("turning")
        let views = classifyViews(bodyFrame(track))
        let right = stepEvents(track).contacts.filter {
            $0.foot == .right && views[$0.frame] == "front"
        }
        XCTAssertGreaterThan(right.count, 1)
        // The front keeps several left contacts but too few right ones.
        // Only around each: a front step needs both ankles.
        for c in right.dropFirst() {
            track.hide(c.frame - 5...c.frame + 5, [Landmark.rightAnkle])
        }
        let scores = scoreWalk(track, table: try table())
        for law in ["narrow_base", "knee_bow", "ankle_collapse"] {
            XCTAssertEqual(try result(scores, law).reason, "not enough steps", law)
        }
        XCTAssertNotNil(try result(scores, "level_columns").score)
        XCTAssertNotNil(try result(scores, "heel_away").score)
    }

    func testFrameLawsNeedASecondInTheirViews() throws {
        let scores = scoreWalk(try golden("turning").slice(0..<150), table: try table())  // 0.7 s turned
        XCTAssertEqual(try result(scores, "limb_cadence").reason, "not enough steps")
        XCTAssertNotNil(try result(scores, "level_columns").score)
    }

    func testMissingPartsAndOverall() throws {
        let table = try table()
        XCTAssertEqual(  // never an experimental law
            scoreWalk(try golden("goata_front"), table: table).overallLaws, front)
        var track = try golden("goata_side")
        let three = scoreWalk(track, table: table)
        XCTAssertEqual(three.overallLaws, side)
        XCTAssertNotNil(three.overall)

        track.hide(track.t.indices, knees)
        let two = scoreWalk(track, table: table)
        XCTAssertEqual(
            try result(two, "back_chain"),
            LawResult(name: "back_chain", measurement: nil, score: nil, reason: "body not visible"))
        XCTAssertEqual(two.overallLaws, ["heel_away", "limb_cadence"])
        XCTAssertNil(two.overall)

        for f in track.t.indices { for i in feet { track.image[f][i].x = .infinity } }
        let one = scoreWalk(track, table: table)
        XCTAssertEqual(try result(one, "heel_away").reason, "feet not visible")
        XCTAssertEqual(one.overallLaws, ["limb_cadence"])
    }

    func testExactlyHalfVisibleIsEnough() throws {
        var track = try golden("goata_side")
        for f in 0..<track.count / 2 { track.world[f][Landmark.leftWrist] = missing }
        XCTAssertEqual(track.count % 2, 0)
        XCTAssertNotNil(try result(scoreWalk(track, table: table()), "limb_cadence").score)
        track.world[track.count / 2][Landmark.leftWrist] = missing
        XCTAssertNil(try result(scoreWalk(track, table: table()), "limb_cadence").score)
    }

    func testLimbSyncPairsOppositeLimbsAndRejectsAStillWrist() throws {
        var track = try golden("goata_side")
        let wrist = track.world[0][Landmark.leftWrist]
        for f in track.t.indices {
            track.world[f].swapAt(Landmark.leftWrist, Landmark.rightWrist)
        }
        let swapped = try result(scoreWalk(track, table: table()), "limb_cadence")
        XCTAssertEqual(try XCTUnwrap(swapped.measurement), -1, accuracy: 1e-9)
        XCTAssertEqual(swapped.score, 0)
        for f in track.t.indices {  // still, but for less than float32 can resolve
            track.world[f][Landmark.leftWrist] = wrist + 1e-7 * Double(f % 2)
        }
        XCTAssertEqual(
            try result(scoreWalk(track, table: table()), "limb_cadence").reason, "body not visible")
    }

    /// One measure over chosen events, with every frame allowed but `hidden`.
    private func measure(
        _ law: String, _ track: Track, _ events: GaitEvents, hidden: [Int] = []
    ) throws -> Double? {
        let frames = track.t.indices.map { !hidden.contains($0) }
        return try XCTUnwrap(measureByLaw[law])(MeasureContext(
            track: track, body: bodyFrame(track), events: events, frames: frames,
            contacts: events.contacts.filter { frames[$0.frame] }))
    }

    private func measure(
        _ law: String, _ track: Track, contacts: [(frame: Int, foot: Foot)],
        toeOffs: [(frame: Int, foot: Foot)] = [], hidden: [Int] = []
    ) throws -> Double? {
        func events(_ list: [(frame: Int, foot: Foot)]) -> [Contact] {
            list.map { Contact(frame: $0.frame, foot: $0.foot, t: track.t[$0.frame]) }
        }
        return try measure(
            law, track, GaitEvents(contacts: events(contacts), toeOffs: events(toeOffs)),
            hidden: hidden)
    }

    /// The loading window's end is exclusive whatever the time origin does to the cutoff's last bit,
    /// and comes early at the same foot's next toe-off.
    func testLoadingStopsBefore300Milliseconds() throws {
        for origin in [0, 0.3, 0.607, 1000.1] {
            var track = facing([(0, 40)])
            for f in track.t.indices {
                track.t[f] = origin + Double(f) / 20
                track.world[f][Landmark.leftKnee] = [0.1, 0.4, 0]
                track.world[f][Landmark.leftAnkle] = [0.1, 0.8, 0]
            }
            func bow(
                kneeInAt frame: Int, toeOff: (frame: Int, foot: Foot)? = nil, hidden: [Int] = []
            ) throws -> Double {
                var track = track
                track.world[frame][Landmark.leftKnee].x = 0
                return try XCTUnwrap(measure(
                    "knee_bow", track, contacts: [(10, .left)], toeOffs: toeOff.map { [$0] } ?? [],
                    hidden: hidden))
            }
            XCTAssertEqual(try bow(kneeInAt: 16), 0, accuracy: 1e-9, "\(origin)")
            XCTAssertGreaterThan(try bow(kneeInAt: 15), 1, "\(origin)")
            XCTAssertEqual(try bow(kneeInAt: 15, hidden: [15]), 0, accuracy: 1e-9, "\(origin)")
            XCTAssertEqual(
                try bow(kneeInAt: 13, toeOff: (13, .left)), 0, accuracy: 1e-9, "\(origin)")
            XCTAssertGreaterThan(try bow(kneeInAt: 13, toeOff: (13, .right)), 1, "\(origin)")
        }
    }

    /// Puts both shoulders 0.50 m from mid-hip, `lean` degrees forward of straight up.
    private func lean(_ track: inout Track, _ degrees: Double, frames: Range<Int>) {
        let forward = bodyFrame(track).forward
        let radians = degrees * .pi / 180
        for f in frames {
            let midHip =
                (track.world[f][Landmark.leftHip] + track.world[f][Landmark.rightHip]) / 2
            // The walker's picture grows, so take this frame's size from a point that stays put.
            let ankle = track.world[f][Landmark.leftAnkle]
            let size = (track.image[f][Landmark.leftAnkle].y - 0.5) * (4 + ankle.z) / ankle.y
            for i in shoulders {
                let p = midHip + 0.5 * (sin(radians) * forward[f] + cos(radians) * up)
                track.world[f][i] = p
                track.image[f][i] = 0.5 + size * SIMD2(p.x, p.y) / (4 + p.z)
            }
        }
    }

    func testBackChainLosesPointsBothWays() throws {
        for degrees in [-3.0, 11] {
            var track = try golden("goata_side")
            lean(&track, degrees, frames: 0..<track.count)
            let law = try result(scoreWalk(track, table: table()), "back_chain")
            XCTAssertEqual(try XCTUnwrap(law.measurement), degrees < 0 ? -3 : 3, accuracy: 0.02)
            XCTAssertEqual(try XCTUnwrap(law.score), 40, accuracy: 0.5, "\(degrees)")
        }
    }

    func testHiddenPassingMomentIsNotUsed() throws {
        let walk = try golden("goata_side")
        let body = bodyFrame(walk)
        let events = stepEvents(walk)
        // Frames where the body has just passed over this ankle.
        func passings(_ ankle: Int) -> [Int] {
            let ahead = walk.t.indices.map { f in
                let p = walk.world[f]
                let midHip = (p[Landmark.leftHip] + p[Landmark.rightHip]) / 2
                return ((p[ankle] - midHip) * body.forward[f]).sum()
            }
            return ahead.indices.dropFirst().filter { ahead[$0 - 1] > 1e-6 && ahead[$0] <= 1e-6 }
        }
        func stack(_ track: Track, hidden: [Int] = []) throws -> Double? {
            try measure("back_chain", track, events, hidden: hidden)
        }
        let i = passings(Landmark.leftAnkle)[1]
        var stooped = walk
        lean(&stooped, 20, frames: i - 3..<i + 5)
        XCTAssertGreaterThan(try XCTUnwrap(stack(stooped)), 1)
        XCTAssertEqual(try XCTUnwrap(stack(stooped, hidden: [i - 1])), 0, accuracy: 0.02)
        for f in i - 1...i + 1 { stooped.world[f][Landmark.leftAnkle] = missing }
        XCTAssertEqual(try XCTUnwrap(stack(stooped)), 0, accuracy: 0.02)

        let left = passings(Landmark.leftAnkle), right = passings(Landmark.rightAnkle)
        var gaps = walk
        let lost = left.map { ($0, Landmark.leftAnkle) } + [(right[0], Landmark.rightAnkle)]
        XCTAssertEqual(lost.count, 5)  // more than half of the eight steps
        for (j, ankle) in lost {
            for f in j - 1...j + 1 { gaps.world[f][ankle] = missing }
        }
        XCTAssertNil(try stack(gaps))
    }

    /// At 15 fps only the two frames around the passing moment are used, and one can't give a line.
    func testBackChainNeedsTwoReadableFramesToFitALine() throws {
        let side = try golden("goata_side")
        let kept = Array(stride(from: 0, to: side.count, by: 2))
        let walk = Track(
            t: kept.map { side.t[$0] }, world: kept.map { side.world[$0] },
            image: kept.map { side.image[$0] }, visibility: kept.map { side.visibility[$0] },
            aspect: side.aspect, roll: kept.map { side.roll[$0] })
        let body = bodyFrame(walk)
        let events = stepEvents(walk)
        XCTAssertNotNil(try measure("back_chain", walk, events))
        for offset in [-1, 0] {
            var hidden = walk
            for (ankle, knee) in [
                (Landmark.leftAnkle, Landmark.leftKnee), (Landmark.rightAnkle, Landmark.rightKnee),
            ] {
                let ahead = walk.t.indices.map { f in
                    let p = walk.world[f]
                    let midHip = (p[Landmark.leftHip] + p[Landmark.rightHip]) / 2
                    return ((p[ankle] - midHip) * body.forward[f]).sum()
                }
                for i in ahead.indices.dropFirst() where ahead[i - 1] > 1e-6 && ahead[i] <= 1e-6 {
                    hidden.world[i + offset][knee] = missing
                }
            }
            XCTAssertNil(try measure("back_chain", hidden, events), "\(offset)")
        }
    }

    func testKneeVsFootNeedsBothFeet() throws {
        var track = try golden("goata_front")
        for f in track.t.indices { track.world[f][Landmark.leftKnee] = missing }
        XCTAssertEqual(
            try result(scoreWalk(track, table: table()), "knee_vs_foot").reason,
            "knee direction unclear")
    }

    func testOverallUsesWeights() throws {
        var track = try golden("goata_front")
        for f in track.t.indices {  // straight legs in the picture: knee_bow scores 50
            for (hip, knee, ankle) in [
                (Landmark.leftHip, Landmark.leftKnee, Landmark.leftAnkle),
                (Landmark.rightHip, Landmark.rightKnee, Landmark.rightAnkle),
            ] {
                track.image[f][knee] = (track.image[f][hip] + track.image[f][ankle]) / 2
            }
        }
        let scores = scoreWalk(track, table: try table())
        XCTAssertEqual(scores.overallLaws, front)
        let (feet, base, bow, columns) = try (
            XCTUnwrap(result(scores, "straight_feet").score),
            XCTUnwrap(result(scores, "narrow_base").score),
            XCTUnwrap(result(scores, "knee_bow").score),
            XCTUnwrap(result(scores, "level_columns").score))
        XCTAssertEqual(bow, 50, accuracy: 1e-6)
        XCTAssertGreaterThan(min(feet, base, columns), 99)
        XCTAssertEqual(
            try XCTUnwrap(scores.overall), (2 * feet + base + bow + columns) / 5, accuracy: 1e-6)
    }

    func testMidstanceUsesAllowedFramesOfBothFeet() throws {
        var track = facing([(45, 60)])
        let forward = bodyFrame(track).forward[0]
        for f in track.t.indices {
            for toe in [Landmark.leftFootIndex, Landmark.rightFootIndex] {
                track.world[f][toe] = 0.2 * forward
            }
        }
        // With no toe-off the middle thirds are 16..<22 and 31..<37.
        func toeOut(hidden: Int? = nil, _ change: (inout Track) -> Void) throws -> Double? {
            var track = track
            change(&track)
            return try measure(
                "straight_feet", track, contacts: [(10, .left), (25, .right)],
                hidden: hidden.map { [$0] } ?? [])
        }
        func lose(_ frames: Range<Int>, _ toe: Int) -> (inout Track) -> Void {
            { track in for f in frames { track.world[f][toe].x = .infinity } }
        }
        func assertStraight(_ angle: Double?, line: UInt = #line) throws {
            XCTAssertEqual(try XCTUnwrap(angle, line: line), 0, accuracy: 1e-9, line: line)
        }
        try assertStraight(toeOut(lose(16..<19, Landmark.leftFootIndex)))
        XCTAssertNil(try toeOut(lose(16..<20, Landmark.leftFootIndex)))
        XCTAssertNil(try toeOut(lose(31..<35, Landmark.rightFootIndex)))
        let turnedOut = { (track: inout Track) in track.world[20][Landmark.leftFootIndex].x += 0.1 }
        XCTAssertGreaterThan(try XCTUnwrap(toeOut(turnedOut)), 1)
        try assertStraight(toeOut(hidden: 20, turnedOut))
    }

    func testFeetShorterThanRoundoffHaveNoDirectionOrLength() throws {
        var track = facing([(0, 60)])
        for f in track.t.indices {
            for toe in [Landmark.leftFootIndex, Landmark.rightFootIndex] {
                track.world[f][toe] = [1e-7, 0, -1e-7]
            }
        }
        for law in ["straight_feet", "ankle_collapse"] {
            XCTAssertNil(try measure(
                law, track, contacts: [(10, .left), (25, .right), (40, .left), (50, .right)]), law)
        }
    }

    // Python raises on some of these; the phone must say it can't tell.
    func testOddInputNeverTraps() throws {
        let table = try table()
        let walk = try golden("goata_front")
        func with(_ change: (inout Track) -> Void) -> Track {
            var track = walk
            change(&track)
            return track
        }
        let odd: [(String, Track)] = [
            ("empty", walk.slice(0..<0)), ("one frame", walk.slice(0..<1)),
            ("two frames", walk.slice(0..<2)),
            ("all NaN", with { t in
                for f in t.t.indices { t.world[f] = Array(repeating: missing, count: Landmark.count) }
            }),
            ("all zero", still(walk.t)),
            ("same time", with { $0.t = $0.t.map { _ in 1 } }),
            ("doubled times", with { t in t.t = t.t.indices.map { Double($0 / 2) / 30 } }),
            ("backwards", with { $0.t.reverse() }),
            ("NaN time", with { $0.t[40] = .nan }),
            ("infinite time", with { $0.t[$0.count - 1] = .infinity }),
        ]
        for (name, track) in odd {
            let scores = scoreWalk(track, table: table)
            XCTAssertEqual(scores.laws.count, 10, name)
            for law in scores.laws { XCTAssertEqual(law.score == nil, law.reason != nil, name) }
            if name != "infinite time" { XCTAssertNil(scores.overall, name) }
        }
        // A turning walk has every law's view, so only the NaN time can stop one.
        var turning = try golden("turning")
        turning.t[40] = .nan
        XCTAssertEqual(
            Set(scoreWalk(turning, table: table).laws.map(\.reason)), ["frame rate too low"])
        XCTAssertEqual(
            scoreWalk(walk.slice(0..<0), table: table).laws[0].reason, "no front view")
        XCTAssertEqual(scoreWalk(walk.slice(0..<1), table: table).laws[0].reason, "not enough steps")
    }

    func testWholeNumberNeverContradictsItsLabel() throws {
        let table = try table()
        func law(_ score: Double) -> Int? { wholeNumber(score) { lawLabel($0, table: table) } }
        func overall(_ score: Double) -> Int? {
            wholeNumber(score) { overallLabel($0, table: table) }
        }
        XCTAssertEqual([0, 49.4, 49.6, 49.9999, 50, 50.4, 59.6, 100].map(law),
            [0, 49, 49, 49, 50, 50, 60, 100])
        XCTAssertEqual([34.6, 35, 35.0001, 35.4, 36.4, 64.4, 64.6, 65].map(overall),
            [35, 35, 36, 36, 36, 64, 64, 65])
        // As Python's `.0f`, which rounds halves to even.
        XCTAssertEqual([72.5, 73.5].map(overall), [72, 74])
        for bad in [Double.nan, .infinity] { XCTAssertNil(law(bad)) }
        for k in 0...10_000 {
            let score = Double(k) / 100
            let (a, b) = (try XCTUnwrap(law(score)), try XCTUnwrap(overall(score)))
            XCTAssertEqual(lawLabel(Double(a), table: table), lawLabel(score, table: table))
            XCTAssertEqual(overallLabel(Double(b), table: table), overallLabel(score, table: table))
            XCTAssertLessThan(max(abs(Double(a) - score), abs(Double(b) - score)), 1)
        }
    }

    func testNotEnoughStepsCoversEveryLaw() throws {
        let table = try table()
        let scores = WalkScores.notEnoughSteps(table)
        XCTAssertEqual(scores.laws.map(\.name), table.laws.map(\.name))
        XCTAssertTrue(scores.laws.allSatisfy { $0.score == nil && $0.reason == "not enough steps" })
        XCTAssertNil(scores.overall)
    }

    // The screen's warning and the scores' "frame rate too low" must agree.
    func testTooSlowAgreesWithTheScores() throws {
        let table = try table()
        let walk = try golden("turning")
        // Camera frames between results at 29.97 fps. The last two both average about 18 a second.
        let camera = 1 / 29.97
        for (steps, slow) in [([1.0], false), ([2], true), ([2, 2, 1], true), ([1, 1, 3], false)] {
            var track = walk
            for f in 1..<track.count { track.t[f] = track.t[f - 1] + steps[f % steps.count] * camera }
            let tooLow = scoreWalk(track, table: table).laws.map { $0.reason == "frame rate too low" }
            XCTAssertEqual(isTooSlow(fps: medianRate(track.t), table: table), slow, "\(steps)")
            XCTAssertEqual(tooLow, tooLow.map { _ in slow }, "\(steps)")
        }
        XCTAssertTrue(isTooSlow(fps: 14.985, table: table))
        XCTAssertFalse(isTooSlow(fps: 15 - 1e-13, table: table))  // roundoff
        XCTAssertFalse(isTooSlow(fps: .nan, table: table))
    }

    func testMedianRate() {
        XCTAssertTrue(medianRate([]).isNaN)
        XCTAssertTrue(medianRate([3]).isNaN)
        XCTAssertEqual(medianRate([0, 0.125, 0.25, 2.25]), 8)  // one long gap doesn't count
        XCTAssertEqual(medianRate([0, 0.25, 0.375]), 6)
    }
}
