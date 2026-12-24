import Foundation
import GoataCore

/// Every landmark at `point`, seen at the image centre with visibility 1.
func still(_ t: [Double], at point: SIMD3<Double> = .zero) -> Track {
    Track(
        t: t,
        world: t.map { _ in Array(repeating: point, count: Landmark.count) },
        image: t.map { _ in Array(repeating: [0.5, 0.5], count: Landmark.count) },
        visibility: t.map { _ in Array(repeating: 1, count: Landmark.count) },
        aspect: .nan, roll: t.map { _ in 0 })
}

/// The walk's steps, as scoring finds them.
func stepEvents(_ track: Track) -> GaitEvents {
    let body = bodyFrame(track)
    let flat = flatten(track, body, classifyViews(body))
    return detectEvents(flat.track, flat.body)
}

extension Track {
    /// Lose joints from the 3D and the picture points together, as clean does.
    mutating func hide(_ frames: some Sequence<Int>, _ joints: [Int]) {
        for f in frames {
            for i in joints {
                world[f][i] = SIMD3(repeating: .nan)
                image[f][i] = SIMD2(repeating: .nan)
            }
        }
    }

    /// Frames in `r`, clipped to the track, retaining original timestamps.
    func slice(_ r: Range<Int>) -> Track {
        let frames = r.clamped(to: 0..<count)
        return Track(
            t: Array(t[frames]), world: Array(world[frames]), image: Array(image[frames]),
            visibility: Array(visibility[frames]), aspect: aspect, roll: Array(roll[frames]))
    }
}

enum Fixtures {
    static let golden: URL = {
        var url = URL(fileURLWithPath: #filePath)
        for _ in 0..<5 { url.deleteLastPathComponent() }  // file, GoataCoreTests, Tests, GoataCore, ios
        return url.appendingPathComponent("tests/fixtures/golden")
    }()

    static func temporaryFile() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".npz")
    }

    static func json<T: Decodable>(_ name: String) throws -> T {
        try JSONDecoder().decode(
            T.self, from: Data(contentsOf: golden.appendingPathComponent(name + ".json")))
    }

    struct RawCase {
        let name: String
        let raw: Track
        let pieces: [Track]  // what Python's clean() makes of `raw`
    }

    static func rawCases() throws -> [RawCase] {
        struct Expected: Decodable {
            struct Piece: Decodable {}
            let pieces: [Piece]
        }
        func track(_ name: String) throws -> Track {
            try Track(npz: NPZ.read(golden.appendingPathComponent(name + ".npz")))
        }
        return try FileManager.default.contentsOfDirectory(at: golden, includingPropertiesForKeys: nil)
            .filter { $0.lastPathComponent.hasPrefix("raw_") && $0.pathExtension == "json" }
            .map { url in
                let name = url.deletingPathExtension().lastPathComponent
                let expected: Expected = try json(name)
                return RawCase(
                    name: name, raw: try track(name),
                    pieces: try expected.pieces.indices.map { try track("\(name)_piece\($0)") })
            }
    }

    /// Where two lists of tracks first differ in any bit (every NaN counts as the same), or nil.
    static func firstDifference(_ actual: [Track], _ expected: [Track]) -> String? {
        func differ(_ a: Double, _ b: Double) -> Bool {
            a.bitPattern != b.bitPattern && !(a.isNaN && b.isNaN)
        }
        guard actual.count == expected.count else {
            return "\(actual.count) pieces, expected \(expected.count)"
        }
        for (k, (a, b)) in zip(actual, expected).enumerated() {
            guard a.count == b.count else {
                return "piece \(k): \(a.count) frames, expected \(b.count)"
            }
            if differ(a.aspect, b.aspect) {
                return "piece \(k): aspect \(a.aspect), expected \(b.aspect)"
            }
            for f in 0..<a.count {
                if differ(a.roll[f], b.roll[f]) {
                    return "piece \(k) frame \(f): roll \(a.roll[f]), expected \(b.roll[f])"
                }
                if differ(a.t[f], b.t[f]) {
                    return "piece \(k) frame \(f): t \(a.t[f]), expected \(b.t[f])"
                }
                for i in 0..<Landmark.count {
                    let at = "piece \(k) frame \(f) landmark \(i)"
                    let (world, image) = (a.world[f][i], a.image[f][i])
                    if (0..<3).contains(where: { differ(world[$0], b.world[f][i][$0]) }) {
                        return "\(at): world \(world), expected \(b.world[f][i])"
                    }
                    if (0..<2).contains(where: { differ(image[$0], b.image[f][i][$0]) }) {
                        return "\(at): image \(image), expected \(b.image[f][i])"
                    }
                    if differ(a.visibility[f][i], b.visibility[f][i]) {
                        return "\(at): visibility \(a.visibility[f][i]), expected \(b.visibility[f][i])"
                    }
                }
            }
        }
        return nil
    }
}
