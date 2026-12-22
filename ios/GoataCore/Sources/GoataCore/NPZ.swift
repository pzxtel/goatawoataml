import Foundation

public enum DType: String, Sendable { case f4 = "<f4", f8 = "<f8" }

public struct NDArray: Sendable {
    public var shape: [Int]
    public var values: [Double]  // C order
    public var dtype: DType

    public init(shape: [Int], values: [Double], dtype: DType) {
        self.shape = shape
        self.values = values
        self.dtype = dtype
    }
}

public struct NPZError: Error, CustomStringConvertible {
    public let description: String
    init(_ description: String) { self.description = description }
}

/// numpy `.npz` files: a zip of `.npy` arrays, stored uncompressed (there is no zlib here).
public enum NPZ {
    private static let localSignature = 0x0403_4b50
    private static let centralSignature = 0x0201_4b50
    private static let endSignature = 0x0605_4b50
    private static let end64Signature = 0x0606_4b50
    private static let locatorSignature = 0x0706_4b50
    private static let magic: [UInt8] = [0x93] + Array("NUMPY".utf8)

    public static func read(_ url: URL) throws -> [String: NDArray] {
        try unzip([UInt8](Data(contentsOf: url)))
    }

    static func unzip(_ bytes: [UInt8]) throws -> [String: NDArray] {

        // Little-endian unsigned field. No valid size, offset or count exceeds the
        // file length, so bounding by it also rules out overflow in later sums.
        func field(_ at: Int, _ width: Int) throws -> Int {
            guard at >= 0, width <= bytes.count, at <= bytes.count - width else {
                throw NPZError("truncated zip")
            }
            var value: UInt64 = 0
            for i in (0..<width).reversed() { value = value << 8 | UInt64(bytes[at + i]) }
            // All ones marks a value held in the zip64 records.
            if width < 8 && value == (1 << (8 * width)) - 1 { return -1 }
            guard value <= UInt64(Int.max) else { throw NPZError("corrupt zip: value too large") }
            return Int(value)
        }
        func bounded(_ value: Int) throws -> Int {
            guard value >= 0, value <= bytes.count else {
                throw NPZError("corrupt or truncated zip: size or offset out of range")
            }
            return value
        }

        // The end record is last, followed only by its comment.
        var end = bytes.count - 22
        while end >= 0, bytes.count - end <= 22 + 0xffff {
            if try field(end, 4) == endSignature,
                end + 22 + Int(bytes[end + 20]) + Int(bytes[end + 21]) << 8 == bytes.count
            {
                break
            }
            end -= 1
        }
        guard end >= 0, bytes.count - end <= 22 + 0xffff else {
            throw NPZError("not a zip file, or truncated")
        }
        var entries = try field(end + 10, 2)
        var at = try field(end + 16, 4)
        if try end >= 20 && field(end - 20, 4) == locatorSignature {
            let end64 = try bounded(field(end - 12, 8))
            guard try field(end64, 4) == end64Signature else {
                throw NPZError("corrupt zip64 end record")
            }
            entries = try field(end64 + 32, 8)
            at = try field(end64 + 48, 8)
        }
        entries = try bounded(entries)
        at = try bounded(at)

        var arrays: [String: NDArray] = [:]
        for _ in 0..<entries {
            guard try field(at, 4) == centralSignature else {
                throw NPZError("corrupt zip directory")
            }
            let method = try field(at + 10, 2)
            let crc = Array(bytes[try bounded(at + 16)..<(try bounded(at + 20))])
            var compressed = try field(at + 20, 4)
            var size = try field(at + 24, 4)
            let nameLength = try bounded(field(at + 28, 2))
            let extraLength = try bounded(field(at + 30, 2))
            let commentLength = try bounded(field(at + 32, 2))
            var local = try field(at + 42, 4)
            let nameStart = try bounded(at + 46)
            var extra = try bounded(nameStart + nameLength)
            let extraEnd = try bounded(extra + extraLength)
            let name = String(decoding: bytes[nameStart..<extra], as: UTF8.self)

            while extra + 4 <= extraEnd {
                let id = try field(extra, 2)
                let length = try bounded(field(extra + 2, 2))
                if id == 1 {  // zip64: only the fields marked above, in this order
                    var value = extra + 4
                    func next() throws -> Int {
                        guard value + 8 <= extra + 4 + length else {
                            throw NPZError("corrupt zip64 extra field")
                        }
                        defer { value += 8 }
                        return try field(value, 8)
                    }
                    if size == -1 { size = try next() }
                    if compressed == -1 { compressed = try next() }
                    if local == -1 { local = try next() }
                }
                extra += 4 + length
            }

            guard method == 0 else {
                throw NPZError("'\(name)' is compressed; only stored entries are supported")
            }
            size = try bounded(size)
            local = try bounded(local)
            guard compressed == size, try field(local, 4) == localSignature else {
                throw NPZError("corrupt zip entry '\(name)'")
            }
            let start = try bounded(
                local + 30 + bounded(field(local + 26, 2)) + bounded(field(local + 28, 2)))
            let payload = bytes[start..<(try bounded(start + size))]
            guard le(Int(crc32(payload)), 4) == crc else { throw NPZError("bad CRC in '\(name)'") }

            let key = name.hasSuffix(".npy") ? String(name.dropLast(4)) : name
            guard arrays[key] == nil else { throw NPZError("duplicate entry '\(name)'") }
            arrays[key] = try parse(Array(payload), name)
            at = try bounded(extraEnd + commentLength)
        }
        return arrays
    }

    public static func write(_ arrays: [(String, NDArray)], to url: URL) throws {
        try zip(arrays.map { ($0.0 + ".npy", try npy($0.1, $0.0)) }).write(to: url, options: .atomic)
    }

    static func zip(_ entries: [(String, [UInt8])]) throws -> Data {
        var body: [UInt8] = []
        var directory: [UInt8] = []
        for (name, payload) in entries {
            // shortcut: no zip64 on write; add it if a record ever nears 4 GiB
            guard body.count + payload.count < 0xffff_0000, entries.count < 0xffff else {
                throw NPZError("too large to write without zip64")
            }
            // Shared by both headers: version 2.0, no flags, stored, 1980-01-01 00:00.
            var common = le(20, 2) + le(0, 2) + le(0, 2) + le(0, 2) + le(0x21, 2)
            common += le(Int(crc32(payload[...])), 4) + le(payload.count, 4) + le(payload.count, 4)
            common += le(name.utf8.count, 2) + le(0, 2)

            directory += le(centralSignature, 4) + le(20, 2) + common
            directory += le(0, 2) + le(0, 2) + le(0, 2) + le(0, 4) + le(body.count, 4)
            directory += Array(name.utf8)

            body += le(localSignature, 4) + common
            body += Array(name.utf8)
            body += payload
        }
        var end = le(endSignature, 4) + le(0, 4) + le(entries.count, 2) + le(entries.count, 2)
        end += le(directory.count, 4) + le(body.count, 4) + le(0, 2)
        return Data(body + directory + end)
    }

    private static func parse(_ bytes: [UInt8], _ name: String) throws -> NDArray {
        guard bytes.count >= 10, bytes.starts(with: magic) else {
            throw NPZError("'\(name)' is not a .npy array")
        }
        let major = bytes[6]
        guard (1...3).contains(major) else {
            throw NPZError("'\(name)': unsupported .npy version \(major)")
        }
        let start = major == 1 ? 10 : 12
        guard bytes.count >= start else { throw NPZError("'\(name)': truncated header") }
        let length = bytes[8..<start].reversed().reduce(0) { $0 << 8 | Int($1) }
        guard length <= bytes.count - start else { throw NPZError("'\(name)': truncated header") }
        let header = String(decoding: bytes[start..<start + length], as: UTF8.self)

        func value(_ key: String) throws -> Substring {
            guard let found = header.range(of: "'\(key)':") else {
                throw NPZError("'\(name)': header has no '\(key)'")
            }
            return header[found.upperBound...].drop(while: { $0 == " " })
        }
        let descr = try value("descr")
        guard let dtype = [DType.f4, .f8].first(where: { descr.hasPrefix("'\($0.rawValue)'") })
        else { throw NPZError("'\(name)': unsupported dtype, only <f4 and <f8") }
        guard try value("fortran_order").hasPrefix("False") else {
            throw NPZError("'\(name)': fortran_order arrays are not supported")
        }
        let tuple = try value("shape")
        guard tuple.hasPrefix("("), let close = tuple.firstIndex(of: ")") else {
            throw NPZError("'\(name)': bad shape")
        }
        let shape = try tuple[tuple.index(after: tuple.startIndex)..<close]
            .split(separator: ",")
            .map { part in
                guard let n = Int(part.trimmingCharacters(in: .whitespaces)), n >= 0 else {
                    throw NPZError("'\(name)': bad shape")
                }
                return n
            }

        let width = dtype == .f4 ? 4 : 8
        var count = 1
        for n in shape {
            let (product, overflow) = count.multipliedReportingOverflow(by: n)
            guard !overflow else { throw NPZError("'\(name)': bad shape") }
            count = product
        }
        let data = start + length
        guard count <= (bytes.count - data) / width, count * width == bytes.count - data else {
            throw NPZError("'\(name)': data length does not match shape \(shape)")
        }
        let values = (0..<count).map { i -> Double in
            var bits: UInt64 = 0
            for b in (0..<width).reversed() { bits = bits << 8 | UInt64(bytes[data + i * width + b]) }
            return dtype == .f4
                ? Double(Float(bitPattern: UInt32(bits))) : Double(bitPattern: bits)
        }
        return NDArray(shape: shape, values: values, dtype: dtype)
    }

    private static func npy(_ array: NDArray, _ name: String) throws -> [UInt8] {
        var count = 1
        for n in array.shape {
            let (product, overflow) = count.multipliedReportingOverflow(by: n)
            guard n >= 0, !overflow else { throw NPZError("'\(name)': bad shape") }
            count = product
        }
        guard count == array.values.count else {
            throw NPZError("'\(name)': \(array.values.count) values for shape \(array.shape)")
        }
        let dimensions = array.shape.map(String.init).joined(separator: ", ")
        let tuple = array.shape.count == 1 ? "(\(dimensions),)" : "(\(dimensions))"
        var header = "{'descr': '\(array.dtype.rawValue)', 'fortran_order': False, 'shape': \(tuple), }"
        // Magic, version, length and header together fill a multiple of 64 bytes.
        header += String(repeating: " ", count: 63 - (10 + header.utf8.count) % 64) + "\n"

        var bytes = magic + [1, 0] + le(header.utf8.count, 2) + Array(header.utf8)
        bytes.reserveCapacity(bytes.count + count * 8)
        for value in array.values {
            switch array.dtype {
            case .f4: bytes += le(Int(Float(value).bitPattern), 4)
            case .f8: withUnsafeBytes(of: value.bitPattern.littleEndian) { bytes += $0 }
            }
        }
        return bytes
    }

    private static func le(_ value: Int, _ width: Int) -> [UInt8] {
        (0..<width).map { UInt8(truncatingIfNeeded: value >> (8 * $0)) }
    }

    private static let crcTable: [UInt32] = (0..<256).map { i in
        (0..<8).reduce(UInt32(i)) { c, _ in c & 1 == 1 ? 0xEDB8_8320 ^ (c >> 1) : c >> 1 }
    }

    private static func crc32(_ bytes: ArraySlice<UInt8>) -> UInt32 {
        ~bytes.reduce(~0) { crcTable[Int(($0 ^ UInt32($1)) & 0xff)] ^ ($0 >> 8) }
    }
}
