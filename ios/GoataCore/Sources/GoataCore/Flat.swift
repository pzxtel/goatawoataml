import Foundation

// An upright, body-scaled skeleton and flat body axes from the picture points.

private let trunkM = 0.5  // mid-hip to mid-shoulder, keeping units close to metres

/// The track with flat world points (z = 0) and the axes that match them.
public func flatten(
    _ track: Track, _ body: BodyFrame, _ views: [String]
) -> (track: Track, body: BodyFrame) {
    let aspect = 0 < track.aspect && track.aspect < .infinity ? track.aspect : .nan
    var flat = track
    flat.world = track.image.indices.map { f in
        let (c, s) = (cos(track.roll[f]), sin(track.roll[f]))
        var points = track.image[f].map { p in
            let x = (p.x - 0.5) * aspect, y = p.y - 0.5
            return SIMD2(x * c - y * s, x * s + y * c)
        }
        let hips = (points[Landmark.leftHip] + points[Landmark.rightHip]) / 2
        let shoulders = (points[Landmark.leftShoulder] + points[Landmark.rightShoulder]) / 2
        points = points.map { $0 - hips }
        let along = shoulders - hips
        let trunk = (along * along).sum().squareRoot()
        let scale = trunkM / (trunk > 0 ? trunk : .nan)
        // z is 0, except that a missing point is missing on every axis.
        return points.map { p in
            let q = p * scale
            return SIMD3(q.x, q.y, 0 * q.x)
        }
    }

    // The view and facing still come from the 3D axes; only the direction is flat.
    var axes = BodyFrame(forward: [], left: [])
    for (view, forward) in zip(views, body.forward) {
        let across: Double = view == "front" ? 1 : view == "back" ? -1 : 0
        let x = forward.x
        let ahead: Double =
            view == "side" || view == "diagonal" ? (x > 0 ? 1 : x < 0 ? -1 : x) : 0
        let unknown = SIMD3(repeating: Double.nan)
        axes.left.append(view.isEmpty ? unknown : SIMD3(across, 0, 0))
        axes.forward.append(view.isEmpty ? unknown : SIMD3(ahead, 0, 0))
    }
    return (flat, axes)
}
