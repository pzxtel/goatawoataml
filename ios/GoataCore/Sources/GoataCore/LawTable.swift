import Foundation

public struct LawSpec: Decodable, Sendable {
    public let name, label, unit, missingReason: String
    public let goataAt, woataAt, weight: Double
    public let views: [String]
    public let stepBased, experimental: Bool
    public let twoSided: Bool  // score the measurement's size, whichever its sign
    public let flat: Bool  // measured from the flat picture, not the 3D points
}

/// The thresholds and constants exported from goata/laws.py.
public struct LawTable: Decodable, Sendable {
    public let rulesVersion: String
    public let views: [String]
    public let minContacts, minContactsPerFoot, minOverallLaws: Int
    public let minFrameLawSeconds, minViewSeconds, minFps, lawGoataScore, overallGoataScore,
        overallWoataScore: Double
    public let laws: [LawSpec]

    /// Throws on a law without a measure: scoring would only report it as "can't tell".
    public static func load(_ url: URL) throws -> LawTable {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let table = try decoder.decode(LawTable.self, from: Data(contentsOf: url))
        try validate(table)
        return table
    }
}
