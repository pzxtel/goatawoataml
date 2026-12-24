import Foundation

/// The angle whose tangent is y / x, in degrees.
func atan2Deg(_ y: Double, _ x: Double) -> Double { atan2(y, x) * (180 / .pi) }

/// Unsigned angle from the camera-facing direction (-z), or NaN if unknown.
public func yawDeg(_ body: BodyFrame) -> [Double] {
    body.forward.map { atan2Deg(hypot($0.x, $0.y), -$0.z) }
}

/// Classify each frame independently, leaving unknown views empty.
public func classifyViews(_ body: BodyFrame) -> [String] {
    // Allow for roundoff in the body axes and angle at inclusive boundaries.
    let tolerance = 360 * Double.ulpOfOne
    return yawDeg(body).map { yaw in
        if yaw.isNaN { return "" }
        if yaw <= 30 + tolerance { return "front" }
        if yaw >= 150 - tolerance { return "back" }
        return yaw >= 60 - tolerance && yaw <= 120 + tolerance ? "side" : "diagonal"
    }
}
