import Foundation

/// Saves walks as records in a folder, off the caller's thread, and keeps those that fail.
/// `@unchecked Sendable`: `waiting` is used on `queue` only.
public final class RecordStore: @unchecked Sendable {
    private let onChange: @Sendable (_ saved: Int, _ unsaved: Int) -> Void
    private let table: LawTable
    private let dataset: URL
    private let queue = DispatchQueue(label: "record-store", qos: .userInitiated)
    private(set) var waiting: [(track: Track, meta: RecordMeta)] = []

    /// `onChange` is called on a background queue, now and after each save, with the number of
    /// complete records in the folder and of walks that couldn't be saved yet.
    public init(
        table: LawTable, dataset: URL,
        onChange: @escaping @Sendable (_ saved: Int, _ unsaved: Int) -> Void
    ) {
        self.table = table
        self.dataset = dataset
        self.onChange = onChange
        save([])
    }

    /// Saves these walks and any that failed before.
    public func save(_ walks: [FinishedWalk]) {
        queue.async { [self] in
            // A retry keeps the id, so it replaces what a failed save left behind.
            waiting += walks.map {
                ($0.track, newRecordMeta(track: $0.track, scores: $0.scores, table: table))
            }
            waiting.removeAll { (try? saveRecord($0.track, $0.meta, dataset: dataset)) != nil }
            let files = Set(
                (try? FileManager.default.contentsOfDirectory(atPath: dataset.path)) ?? [])
            let records = files.filter {
                $0.hasSuffix(".json") && files.contains($0.dropLast(5) + ".npz")
            }
            onChange(records.count, waiting.count)
        }
    }

    /// Calls `done` once every save asked for so far has been tried.
    public func afterSaves(_ done: @escaping @Sendable () -> Void) { queue.async(execute: done) }
}
