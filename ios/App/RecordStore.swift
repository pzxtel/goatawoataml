import Foundation
import GoataCore

/// Saves walks as records in Documents/dataset, which the Files app and a PC can open.
/// `@unchecked Sendable`: `waiting` is used on `queue` only.
final class RecordStore: @unchecked Sendable {
    /// Called on a background queue with the number of records in the folder and of walks that
    /// couldn't be saved yet.
    private let onChange: @Sendable (_ saved: Int, _ unsaved: Int) -> Void
    private let table: LawTable
    private let dataset = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("dataset")
    private let queue = DispatchQueue(label: "record-store", qos: .userInitiated)
    private var waiting: [(track: Track, meta: RecordMeta)] = []

    init(table: LawTable, onChange: @escaping @Sendable (_ saved: Int, _ unsaved: Int) -> Void) {
        self.table = table
        self.onChange = onChange
        save([])
    }

    /// Saves these walks and any that failed before.
    func save(_ walks: [FinishedWalk]) {
        queue.async { [self] in
            // A retry keeps the id, so it replaces what a failed save left behind.
            waiting += walks.map {
                ($0.track, newRecordMeta(track: $0.track, scores: $0.scores, table: table))
            }
            waiting.removeAll { (try? saveRecord($0.track, $0.meta, dataset: dataset)) != nil }
            // A record's .json is written last, so each one is a complete record.
            let files = (try? FileManager.default.contentsOfDirectory(atPath: dataset.path)) ?? []
            onChange(files.filter { $0.hasSuffix(".json") }.count, waiting.count)
        }
    }

    /// Calls `done` once every save asked for so far has been tried.
    func afterSaves(_ done: @escaping @Sendable () -> Void) { queue.async(execute: done) }
}
