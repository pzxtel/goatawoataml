import Foundation
import XCTest
@testable import GoataCore

final class RecordStoreTests: XCTestCase {
    private let folder = FileManager.default.temporaryDirectory
        .appendingPathComponent(UUID().uuidString)
    private var dataset: URL { folder.appendingPathComponent("dataset") }

    override func setUpWithError() throws {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    }

    override func tearDown() { try? FileManager.default.removeItem(at: folder) }

    /// What a store reports, for reading once its queue is idle.
    private final class Reports: @unchecked Sendable {
        private let lock = NSLock()
        private var all: [[Int]] = []
        func add(_ saved: Int, _ unsaved: Int) { lock.withLock { all.append([saved, unsaved]) } }
        var last: [Int]? { lock.withLock { all.last } }
    }

    private func walk() throws -> FinishedWalk {
        let track = try Track(
            npz: NPZ.read(Fixtures.golden.appendingPathComponent("raw_noisy_piece0.npz")))
        return FinishedWalk(track: track, scores: scoreWalk(track, table: try table()))
    }

    private func table() throws -> LawTable {
        try LawTable.load(Fixtures.golden.appendingPathComponent("laws.json"))
    }

    private func store(_ reports: Reports) throws -> RecordStore {
        RecordStore(table: try table(), dataset: dataset) { reports.add($0, $1) }
    }

    /// Waits for the store, then returns the ids of the walks it still holds.
    private func waiting(_ store: RecordStore) -> [String] {
        nonisolated(unsafe) var ids: [String] = []
        let done = expectation(description: "saves tried")
        store.afterSaves {
            ids = store.waiting.map(\.meta.id)
            done.fulfill()
        }
        wait(for: [done], timeout: 30)
        return ids
    }

    private func files() throws -> [String] {
        try FileManager.default.contentsOfDirectory(atPath: dataset.path).sorted()
    }

    func testFailedSaveIsKeptReportedAndRetriedUnderItsId() throws {
        try Data().write(to: dataset)  // a file where the folder should be
        let reports = Reports()
        let store = try store(reports)
        store.save([try walk()])
        let first = waiting(store)
        XCTAssertEqual(first.count, 1)
        XCTAssertEqual(reports.last, [0, 1])

        store.save([try walk()])
        let both = waiting(store)
        XCTAssertEqual(both.count, 2)
        XCTAssertEqual(both.first, first.first)
        XCTAssertEqual(reports.last, [0, 2])

        try FileManager.default.removeItem(at: dataset)
        store.save([])
        XCTAssertEqual(waiting(store), [])
        XCTAssertEqual(reports.last, [2, 0])
        XCTAssertEqual(try files(), both.flatMap { [$0 + ".json", $0 + ".npz"] }.sorted())
        let back = try Track(npz: NPZ.read(dataset.appendingPathComponent(both[0] + ".npz")))
        XCTAssertNil(Fixtures.firstDifference([back], [try walk().track]))
    }

    func testCountsCompleteRecordsOnly() throws {
        let reports = Reports()
        let first = try store(reports)
        XCTAssertEqual(waiting(first), [])
        XCTAssertEqual(reports.last, [0, 0])  // no folder yet
        first.save([try walk()])
        XCTAssertEqual(waiting(first), [])
        XCTAssertEqual(reports.last, [1, 0])

        for name in ["a.npz", "b.json", "notes.txt"] {
            try Data().write(to: dataset.appendingPathComponent(name))
        }
        let next = try store(reports)  // the next launch counts what is there
        XCTAssertEqual(waiting(next), [])
        XCTAssertEqual(reports.last, [1, 0])
    }
}
