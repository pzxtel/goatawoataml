import Foundation

/// MediaPipe Pose landmark indices.
public enum Landmark {
    public static let count = 33, nose = 0, leftEar = 7, rightEar = 8,
        leftShoulder = 11, rightShoulder = 12, leftWrist = 15, rightWrist = 16, leftHip = 23,
        rightHip = 24, leftKnee = 25, rightKnee = 26, leftAnkle = 27, rightAnkle = 28,
        leftHeel = 29, rightHeel = 30, leftFootIndex = 31, rightFootIndex = 32
}

// World coordinates are hip-centred, with x right, y down and z away.
public let up = SIMD3<Double>(0, -1, 0)

/// The median number of frames a second at these times; NaN if there are fewer than two.
public func medianRate(_ t: [Double]) -> Double {
    guard t.count > 1 else { return .nan }
    let rates = (1..<t.count).map { 1 / (t[$0] - t[$0 - 1]) }
    if rates.contains(where: \.isNaN) { return .nan }  // as numpy; NaN also breaks sorting
    let sorted = rates.sorted()
    return (sorted[(sorted.count - 1) / 2] + sorted[sorted.count / 2]) / 2
}

/// Time-aligned skeleton frames. NaN marks missing values.
public struct Track: Equatable, Sendable {
    public var t: [Double]  // F seconds
    public var world: [[SIMD3<Double>]]  // F × 33 metres
    public var image: [[SIMD2<Double>]]  // F × 33 normalized
    public var visibility: [[Double]]  // F × 33
    public var aspect: Double  // picture width / height once upright, NaN if unknown
    public var roll: [Double]  // F camera roll in radians, 0 when level

    public init(
        t: [Double], world: [[SIMD3<Double>]], image: [[SIMD2<Double>]], visibility: [[Double]],
        aspect: Double, roll: [Double]
    ) {
        precondition(
            world.count == t.count && image.count == t.count && visibility.count == t.count
                && world.allSatisfy { $0.count == Landmark.count }
                && image.allSatisfy { $0.count == Landmark.count }
                && visibility.allSatisfy { $0.count == Landmark.count }
                && roll.count == t.count,
            "Track arrays must be F, F × 33, F × 33, F × 33, F")
        self.t = t
        self.world = world
        self.image = image
        self.visibility = visibility
        self.aspect = aspect
        self.roll = roll
    }

    public var count: Int { t.count }

    public var fps: Double { medianRate(t) }

    public var duration: Double { count > 0 ? t[count - 1] - t[0] : 0 }
}

extension Track {
    /// Builds a track from a record's arrays, rejecting any that disagree on shape.
    public init(npz: [String: NDArray]) throws {
        func array(_ key: String, _ shape: [Int]) throws -> [Double] {
            guard let array = npz[key] else { throw NPZError("missing array '\(key)'") }
            guard array.shape == shape, array.values.count == shape.reduce(1, *) else {
                throw NPZError("array '\(key)' has shape \(array.shape), expected \(shape)")
            }
            return array.values
        }
        guard let frames = npz["t"]?.values.count else { throw NPZError("missing array 't'") }
        let n = Landmark.count
        let t = try array("t", [frames])
        let world = try array("world", [frames, n, 3])
        let image = try array("image", [frames, n, 2])
        let visibility = try array("visibility", [frames, n])
        // Older records saved neither; a shape without its tilt is a damaged record.
        let shaped = npz["aspect"] != nil
        let aspect = shaped ? try array("aspect", [1])[0] : .nan
        let roll = shaped ? try array("roll", [frames]) : Array(repeating: 0, count: frames)
        self.init(
            t: t,
            world: (0..<frames).map { f in
                (0..<n).map { i in
                    let at = (f * n + i) * 3
                    return SIMD3(world[at], world[at + 1], world[at + 2])
                }
            },
            image: (0..<frames).map { f in
                (0..<n).map { i in
                    let at = (f * n + i) * 2
                    return SIMD2(image[at], image[at + 1])
                }
            },
            visibility: (0..<frames).map { f in Array(visibility[f * n..<(f + 1) * n]) },
            aspect: aspect, roll: roll)
    }

    /// The arrays of a walk record, in the record's dtypes.
    public func npzArrays() -> [(String, NDArray)] {
        let n = Landmark.count
        return [
            ("t", NDArray(shape: [count], values: t, dtype: .f8)),
            ("world", NDArray(
                shape: [count, n, 3],
                values: world.flatMap { $0.flatMap { [$0.x, $0.y, $0.z] } }, dtype: .f4)),
            ("image", NDArray(
                shape: [count, n, 2],
                values: image.flatMap { $0.flatMap { [$0.x, $0.y] } }, dtype: .f4)),
            ("visibility", NDArray(
                shape: [count, n], values: visibility.flatMap { $0 }, dtype: .f4)),
            ("aspect", NDArray(shape: [1], values: [aspect], dtype: .f8)),
            ("roll", NDArray(shape: [count], values: roll, dtype: .f4)),
        ]
    }
}
