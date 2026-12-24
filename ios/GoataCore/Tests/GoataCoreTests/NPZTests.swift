import XCTest
@testable import GoataCore

final class NPZTests: XCTestCase {
    private var file = Fixtures.temporaryFile()

    override func tearDown() {
        try? FileManager.default.removeItem(at: file)
    }

    private func read(_ bytes: [UInt8]) throws -> [String: NDArray] {
        try NPZ.unzip(bytes)
    }

    private func written(_ arrays: [(String, NDArray)]) throws -> [UInt8] {
        try NPZ.write(arrays, to: file)
        return [UInt8](try Data(contentsOf: file))
    }

    private let small = NDArray(shape: [2, 2], values: [1.5, .nan, -2, 0.1], dtype: .f8)

    private func assertSame(_ a: NDArray?, _ b: NDArray, line: UInt = #line) {
        XCTAssertEqual(a?.shape, b.shape, line: line)
        XCTAssertEqual(a?.dtype, b.dtype, line: line)
        XCTAssertEqual(a?.values.map(\.bitPattern), b.values.map(\.bitPattern), line: line)
    }

    private func assertThrows(_ bytes: [UInt8], _ expected: String, line: UInt = #line) {
        XCTAssertThrowsError(try read(bytes), line: line) { error in
            XCTAssertTrue("\(error)".contains(expected), "\(error)", line: line)
        }
    }

    func testReadsGoldenNpz() throws {
        let npz = try NPZ.read(Fixtures.golden.appendingPathComponent("goata_front.npz"))
        XCTAssertEqual(Set(npz.keys), ["t", "world", "image", "visibility", "aspect", "roll"])
        let frames = npz["t"]!.shape[0]
        XCTAssertEqual(npz["world"]!.shape, [frames, 33, 3])
        XCTAssertEqual(npz["t"]!.dtype, .f8)

        let track = try Track(npz: npz)
        XCTAssertEqual(track.count, frames)
        XCTAssertEqual(track.world[1][2].y, npz["world"]!.values[(33 + 2) * 3 + 1])
        XCTAssertEqual(track.image[1][2].y, npz["image"]!.values[(33 + 2) * 2 + 1])
        XCTAssertEqual(track.visibility[1][2], npz["visibility"]!.values[33 + 2])
    }

    func testRoundTripKeepsDtypeShapeAndNaN() throws {
        var values = (0..<198).map { Double(Float($0) / 7) }
        values[5] = .nan
        let world = NDArray(shape: [2, 33, 3], values: values, dtype: .f4)
        let t = NDArray(shape: [2], values: [0.1, 1.0 / 3], dtype: .f8)
        let npz = try read(written([("world", world), ("t", t)]))
        assertSame(npz["world"], world)
        assertSame(npz["t"], t)
    }

    func testF4IsRoundedThroughFloat() throws {
        let npz = try read(written([("a", NDArray(shape: [1], values: [0.1], dtype: .f4))]))
        XCTAssertEqual(npz["a"]!.values, [Double(Float(0.1))])
    }

    func testTrackRoundTripsInRecordDtypes() throws {
        let track = Track(
            t: [0, 0.5],
            world: Array(repeating: Array(repeating: [0.25, 0.5, -1], count: 33), count: 2),
            image: Array(repeating: Array(repeating: [0.25, 0.75], count: 33), count: 2),
            visibility: Array(repeating: Array(repeating: 0.5, count: 33), count: 2),
            aspect: 9.0 / 16, roll: [-0.25, 0.125])
        let arrays = track.npzArrays()
        XCTAssertEqual(arrays.map(\.0), ["t", "world", "image", "visibility", "aspect", "roll"])
        XCTAssertEqual(arrays.map(\.1.dtype), [.f8, .f4, .f4, .f4, .f8, .f4])
        XCTAssertEqual(try Track(npz: read(written(arrays))), track)
    }

    func testRecordWithoutAPictureShapeHasNoneAndLevelCamera() throws {
        var npz = try NPZ.read(Fixtures.golden.appendingPathComponent("goata_front.npz"))
        (npz["aspect"], npz["roll"]) = (nil, nil)  // as older records are
        let track = try Track(npz: npz)
        XCTAssertTrue(track.aspect.isNaN)
        XCTAssertEqual(track.roll, Array(repeating: 0, count: track.count))

        var shaped = npz
        shaped["aspect"] = NDArray(shape: [1], values: [1], dtype: .f8)
        XCTAssertThrowsError(try Track(npz: shaped))  // a shape without its tilt
        shaped["roll"] = NDArray(shape: [1], values: [0], dtype: .f4)
        XCTAssertThrowsError(try Track(npz: shaped))
        shaped["roll"] = NDArray(
            shape: [track.count], values: Array(repeating: 0, count: track.count), dtype: .f4)
        XCTAssertEqual(try Track(npz: shaped).aspect, 1)
        shaped["aspect"] = NDArray(shape: [0], values: [], dtype: .f8)
        XCTAssertThrowsError(try Track(npz: shaped))
    }

    func testTrackRejectsBadShapes() throws {
        let good = try NPZ.read(Fixtures.golden.appendingPathComponent("goata_front.npz"))
        var missing = good
        missing["t"] = nil
        XCTAssertThrowsError(try Track(npz: missing))
        for key in ["t", "world", "image", "visibility"] {
            var bad = good
            bad[key] = NDArray(shape: [1], values: [0], dtype: .f8)
            XCTAssertThrowsError(try Track(npz: bad), key)
            bad[key] = NDArray(shape: good[key]!.shape, values: [], dtype: .f8)
            XCTAssertThrowsError(try Track(npz: bad), key)
        }
    }

    func testWrittenZipHas1980Timestamps() throws {
        let bytes = try written([("a", small), ("b", small)])
        var at = 0, headers = 0
        while bytes[at..<at + 4].elementsEqual([0x50, 0x4b, 3, 4]) {
            XCTAssertEqual(Array(bytes[at + 10..<at + 14]), [0, 0, 0x21, 0])
            let size = Int(bytes[at + 18]) | Int(bytes[at + 19]) << 8
            at += 30 + Int(bytes[at + 26]) + Int(bytes[at + 28]) + size
            headers += 1
        }
        XCTAssertEqual(headers, 2)
    }

    func testEveryTruncationThrows() throws {
        let bytes = try written([("a", small)])
        for length in 0..<bytes.count {
            XCTAssertThrowsError(try read(Array(bytes.prefix(length))), "length \(length)")
        }
    }

    func testNoSingleByteCorruptionCrashes() throws {
        let bytes = try written([("a", small)])
        for at in bytes.indices {
            for value: UInt8 in [0, 1, 0x7f, 0xff, bytes[at] ^ 0x20] {
                var bad = bytes
                bad[at] = value
                _ = try? read(bad)
            }
        }
    }

    func testRejectsCompressedEntry() throws {
        var bytes = try written([("a", small)])
        let central = try XCTUnwrap(bytes.indices.dropLast(3).first {
            bytes[$0..<$0 + 4].elementsEqual([0x50, 0x4b, 1, 2])
        })
        bytes[central + 10] = 8  // deflate
        assertThrows(bytes, "compressed")
    }

    func testRejectsBadCRC() throws {
        var bytes = try written([("a", small)])
        bytes[30 + 5 + 64] ^= 1  // first data byte: local header, "a.npy", npy header
        assertThrows(bytes, "CRC")
    }

    func testRejectsBadNpy() throws {
        func npy(_ header: String, data: Int, version: UInt8 = 1) -> [UInt8] {
            var bytes: [UInt8] = [0x93] + Array("NUMPY".utf8) + [version, 0, UInt8(header.utf8.count), 0]
            if version > 1 { bytes += [0, 0] }
            return bytes + Array(header.utf8) + Array(repeating: 0, count: data)
        }
        func zipped(_ payload: [UInt8]) throws -> [UInt8] {
            [UInt8](try NPZ.zip([("a.npy", payload)]))
        }
        let ok = "{'descr': '<f8', 'fortran_order': False, 'shape': (2,), }"
        for version: UInt8 in 1...3 {
            XCTAssertEqual(try read(zipped(npy(ok, data: 16, version: version)))["a"]?.shape, [2])
        }
        let cases: [(String, Int, String)] = [
            (ok.replacingOccurrences(of: "<f8", with: "<i8"), 16, "dtype"),
            (ok.replacingOccurrences(of: "<f8", with: ">f8"), 16, "dtype"),
            (ok.replacingOccurrences(of: "False", with: "True"), 16, "fortran"),
            (ok, 15, "length"),
            (ok, 24, "length"),
            (ok.replacingOccurrences(of: "(2,)", with: "(-2,)"), 16, "shape"),
            (ok.replacingOccurrences(of: "(2,)", with: "(4294967296, 4294967296)"), 16, "shape"),
            (ok.replacingOccurrences(of: "(2,)", with: "(x,)"), 16, "shape"),
            ("{}", 0, "header"),
        ]
        for (header, data, expected) in cases {
            assertThrows(try zipped(npy(header, data: data)), expected)
        }
        assertThrows(try zipped(npy(ok, data: 16, version: 4)), "version")
        assertThrows(try zipped(Array("not an array".utf8)), "not a .npy")
    }

    func testRejectsMismatchedValuesOnWrite() {
        XCTAssertThrowsError(try NPZ.write([("a", NDArray(shape: [3], values: [1], dtype: .f8))], to: file))
        XCTAssertFalse(FileManager.default.fileExists(atPath: file.path))
    }
}
