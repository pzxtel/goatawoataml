import Foundation

public struct LawSpec: Decodable, Sendable {
    public let name, label, unit, missingReason: String
    public let goataAt, woataAt: Double
    public let views: [String]
    public let stepBased, experimental: Bool
}

/// The thresholds and constants exported from goata/laws.py.
public struct LawTable: Decodable, Sendable {
    public let rulesVersion: String
    public let views: [String]
    public let minContacts, minContactsPerFoot, minOverallLaws: Int
    public let minFrameLawSeconds, minViewSeconds, minFps, lawGoataScore, overallGoataScore,
        overallWoataScore: Double
    public let laws: [LawSpec]

    public static func load(_ url: URL) throws -> LawTable {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(LawTable.self, from: Data(contentsOf: url))
    }
}
