import Foundation

enum Fixtures {
    static let golden: URL = {
        var url = URL(fileURLWithPath: #filePath)
        for _ in 0..<5 { url.deleteLastPathComponent() }  // file, GoataCoreTests, Tests, GoataCore, ios
        return url.appendingPathComponent("tests/fixtures/golden")
    }()

    static func temporaryFile() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".npz")
    }
}
