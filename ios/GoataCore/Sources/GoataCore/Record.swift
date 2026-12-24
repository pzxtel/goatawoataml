import Foundation

/// A walk record's `.json`: the keys of goata/record.py's META_KEYS.
public struct RecordMeta: Encodable, Sendable {
    /// Writes nil as `null`; the synthesized encoding of a plain optional omits the key.
    struct OrNull<Value: Encodable & Sendable>: Encodable, Sendable {
        let value: Value?

        func encode(to encoder: any Encoder) throws {
            var container = encoder.singleValueContainer()
            if let value { try container.encode(value) } else { try container.encodeNil() }
        }
    }

    struct Law: Encodable, Sendable {
        let measurement, score: OrNull<Double>
        let reason: OrNull<String>
    }

    struct Labels: Encodable, Sendable {
        let laws: [String: String]
        let overall: OrNull<String>
    }

    public let id: String
    let fps, duration_s: OrNull<Double>
    let n_contacts: Int
    let views_seen: [String]
    let source, trust, group, rules_version: String
    let laws: [String: Law]
    let overall: OrNull<Double>
    let overall_laws: [String]
    let labels: Labels
}

/// The record of a live walk, labelled by the rules.
public func newRecordMeta(
    track: Track, scores: WalkScores, table: LawTable,
    id: String = UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
) -> RecordMeta {
    func number(_ value: Double?) -> RecordMeta.OrNull<Double> {
        .init(value: value.flatMap { $0.isFinite ? $0 : nil })
    }
    let laws = scores.laws.map {
        ($0.name, RecordMeta.Law(
            measurement: number($0.measurement), score: number($0.score),
            reason: .init(value: $0.reason)))
    }
    let labels = scores.laws.map { ($0.name, lawLabel($0.score, table: table)) }
    return RecordMeta(
        id: id, fps: number(track.fps), duration_s: number(track.duration),
        n_contacts: scores.nContacts, views_seen: scores.viewsSeen,
        source: "live", trust: "auto", group: "", rules_version: table.rulesVersion,
        laws: Dictionary(uniqueKeysWithValues: laws),
        overall: number(scores.overall), overall_laws: scores.overallLaws,
        labels: .init(
            laws: Dictionary(uniqueKeysWithValues: labels),
            overall: .init(value: overallLabel(scores.overall, table: table))))
}

/// Writes `<id>.npz`, then `<id>.json`, each atomically: a `.json` never lacks its `.npz`.
public func saveRecord(_ track: Track, _ meta: RecordMeta, dataset: URL) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
    let json = try encoder.encode(meta)
    try FileManager.default.createDirectory(at: dataset, withIntermediateDirectories: true)
    try NPZ.write(track.npzArrays(), to: dataset.appendingPathComponent(meta.id + ".npz"))
    try json.write(to: dataset.appendingPathComponent(meta.id + ".json"), options: .atomic)
}
