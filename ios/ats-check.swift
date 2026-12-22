// CI check: does App Transport Security, as set in the Info.plist linked into this program, block
// the host MediaPipe sends usage statistics to? Usage: ats-check blocked|open
import Foundation

func failure(_ address: String) async -> (any Error)? {
    do {
        let session = URLSession(configuration: .ephemeral)
        let (_, response) = try await session.data(from: URL(string: address)!)
        print(address, "connected, HTTP", (response as? HTTPURLResponse)?.statusCode ?? 0)
        return nil
    } catch {
        print(address, "failed:", error)
        return error
    }
}

let statistics = await failure("https://play.googleapis.com/log")
let other = await failure("https://storage.googleapis.com/")
let untrusted: [URLError.Code] = [.secureConnectionFailed, .serverCertificateUntrusted]
let blocked = (statistics as? URLError).map { untrusted.contains($0.code) } ?? false
let expected = CommandLine.arguments[1] == "blocked" ? blocked : statistics == nil
exit(expected && other == nil ? 0 : 1)
