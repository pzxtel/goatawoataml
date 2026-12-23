import Foundation
import XCTest
@testable import GoataCore

final class RecordTests: XCTestCase {
    private static let sampleId = "5a3f1c9e7b2d4e60a1c8f4d2b9e07361"
    private let folder = FileManager.default.temporaryDirectory
        .appendingPathComponent(UUID().uuidString)

    override func tearDown() {
        try? FileManager.default.removeItem(at: folder)
    }

    private func table() throws -> LawTable {
        try LawTable.load(Fixtures.golden.appendingPathComponent("laws.json"))
    }

    private func walk() throws -> Track {
        try Track(npz: NPZ.read(Fixtures.golden.appendingPathComponent("raw_noisy_piece0.npz")))
    }

    private func object(_ meta: RecordMeta) throws -> [String: Any] {
        try XCTUnwrap(
            JSONSerialization.jsonObject(with: JSONEncoder().encode(meta)) as? [String: Any])
    }

    func testRecordMetaKeysAndNulls() throws {
        let table = try table()
        let track = try walk().slice(0..<1)  // no fps, no views: nothing can be told
        let json = try object(
            newRecordMeta(track: track, scores: scoreWalk(track, table: table), table: table))

        XCTAssertEqual(
            Set(json.keys),
            [
                "id", "fps", "duration_s", "n_contacts", "views_seen", "source", "trust",
                "group", "rules_version", "laws", "overall", "overall_laws", "labels",
            ])
        let id = try XCTUnwrap(json["id"] as? String)
        XCTAssertEqual(id.count, 32)
        XCTAssertTrue(id.allSatisfy { "0123456789abcdef".contains($0) }, id)
        XCTAssertEqual(json["source"] as? String, "live")
        XCTAssertEqual(json["trust"] as? String, "auto")
        XCTAssertEqual(json["group"] as? String, "")
        XCTAssertEqual(json["rules_version"] as? String, table.rulesVersion)
        XCTAssertTrue(json["fps"] is NSNull)
        XCTAssertTrue(json["overall"] is NSNull)

        let laws = try XCTUnwrap(json["laws"] as? [String: [String: Any]])
        XCTAssertEqual(Set(laws.keys), Set(table.laws.map(\.name)))
        for (name, law) in laws {
            XCTAssertEqual(Set(law.keys), ["measurement", "score", "reason"], name)
            XCTAssertTrue(law["measurement"] is NSNull, name)
            XCTAssertTrue(law["score"] is NSNull, name)
            XCTAssertNotNil(law["reason"] as? String, name)
        }
        let labels = try XCTUnwrap(json["labels"] as? [String: Any])
        XCTAssertEqual(Set(labels.keys), ["laws", "overall"])
        XCTAssertTrue(labels["overall"] is NSNull)
        XCTAssertEqual(
            labels["laws"] as? [String: String],
            Dictionary(uniqueKeysWithValues: table.laws.map { ($0.name, "cant_tell") }))
    }

    func testNonFiniteNumbersAreNull() throws {
        let table = try table()
        let scores = WalkScores(
            laws: [LawResult(name: "head_control", measurement: .nan, score: .infinity, reason: nil)],
            overall: .nan, overallLaws: [], nContacts: 0, viewsSeen: [])
        var track = try walk().slice(0..<2)
        track.t = [0, .infinity]
        let json = try object(newRecordMeta(track: track, scores: scores, table: table))

        XCTAssertTrue(json["duration_s"] is NSNull)
        XCTAssertTrue(json["overall"] is NSNull)
        let law = try XCTUnwrap((json["laws"] as? [String: [String: Any]])?["head_control"])
        XCTAssertTrue(law["measurement"] is NSNull)
        XCTAssertTrue(law["score"] is NSNull)
        XCTAssertTrue(law["reason"] is NSNull)
    }

    func testSaveRecordWritesOnlyTheRecord() throws {
        let table = try table()
        let track = try walk()
        let meta = newRecordMeta(track: track, scores: scoreWalk(track, table: table), table: table)
        let dataset = folder.appendingPathComponent("dataset")  // neither level exists yet
        try saveRecord(track, meta, dataset: dataset)

        XCTAssertEqual(
            try FileManager.default.contentsOfDirectory(atPath: dataset.path).sorted(),
            ["\(meta.id).json", "\(meta.id).npz"])
        let back = try Track(npz: NPZ.read(dataset.appendingPathComponent(meta.id + ".npz")))
        XCTAssertEqual(back.t, track.t)
        XCTAssertEqual(back.world[1][2].y, Double(Float(track.world[1][2].y)))
        let data = try Data(contentsOf: dataset.appendingPathComponent(meta.id + ".json"))
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(json["id"] as? String, meta.id)
    }

    func testSavingTheSampleWritesTheSameBytes() throws {
        let sample = Fixtures.golden.deletingLastPathComponent()
            .appendingPathComponent("swift/\(Self.sampleId).npz")
        let table = try table()
        let track = try Track(npz: NPZ.read(sample))
        let meta = newRecordMeta(
            track: track, scores: scoreWalk(track, table: table), table: table, id: Self.sampleId)
        try saveRecord(track, meta, dataset: folder)
        let saved = folder.appendingPathComponent(sample.lastPathComponent)
        XCTAssertTrue(try Data(contentsOf: saved) == Data(contentsOf: sample))
    }

    /// Regenerates tests/fixtures/swift, which tests/test_swift_records.py loads.
    func testWriteSample() throws {
        guard let path = ProcessInfo.processInfo.environment["GOATA_WRITE_SWIFT_SAMPLE"],
            FileManager.default.fileExists(atPath: path)
        else { throw XCTSkip("set GOATA_WRITE_SWIFT_SAMPLE to a directory") }
        let table = try table()
        let track = try walk()
        let meta = newRecordMeta(
            track: track, scores: scoreWalk(track, table: table), table: table,
            id: Self.sampleId)
        try saveRecord(track, meta, dataset: URL(fileURLWithPath: path))
    }
}
