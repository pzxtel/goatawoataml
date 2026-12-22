import GoataCore
import SwiftUI

/// The tracked skeleton over a preview that fits in the view. NaN points are not drawn.
struct StickFigureView: View {
    let landmarks: [SIMD2<Double>]?  // 0...1 across the image
    let imageSize: CGSize

    // The bones and colours of goata/preview.py; 13 and 14 are the elbows.
    private static let bones: [(Color, [Int])] = [
        (
            Color(red: 0.91, green: 0.93, blue: 0.95),
            [
                Landmark.leftShoulder, Landmark.rightShoulder, Landmark.rightHip,
                Landmark.leftHip, Landmark.leftShoulder,
            ]
        ),
        (left, [Landmark.leftWrist, 13, Landmark.leftShoulder]),
        (
            left,
            [
                Landmark.leftHip, Landmark.leftKnee, Landmark.leftAnkle, Landmark.leftHeel,
                Landmark.leftFootIndex, Landmark.leftAnkle,
            ]
        ),
        (right, [Landmark.rightWrist, 14, Landmark.rightShoulder]),
        (
            right,
            [
                Landmark.rightHip, Landmark.rightKnee, Landmark.rightAnkle, Landmark.rightHeel,
                Landmark.rightFootIndex, Landmark.rightAnkle,
            ]
        ),
    ]
    private static let left = Color(red: 0.45, green: 0.88, blue: 0.67)
    private static let right = Color(red: 1.0, green: 0.72, blue: 0.44)

    var body: some View {
        Canvas { context, size in
            guard let landmarks else { return }
            // Like the preview's resizeAspect: centred, with the whole image visible.
            let scale = min(size.width / imageSize.width, size.height / imageSize.height)
            let points = landmarks.map {
                CGPoint(
                    x: size.width / 2 + ($0.x - 0.5) * imageSize.width * scale,
                    y: size.height / 2 + ($0.y - 0.5) * imageSize.height * scale)
            }
            for (color, joints) in Self.bones {
                var path = Path()
                for (a, b) in zip(joints, joints.dropFirst())
                where points[a].x.isFinite && points[b].x.isFinite {
                    path.move(to: points[a])
                    path.addLine(to: points[b])
                }
                context.stroke(
                    path, with: .color(color), style: StrokeStyle(lineWidth: 4, lineCap: .round))
            }
        }
        .accessibilityHidden(true)
    }
}
