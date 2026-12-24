import GoataCore
import SwiftUI

/// The tracked skeleton and arrows over a preview that fits in the view. NaN points are not drawn.
struct StickFigureView: View {
    let landmarks: [SIMD2<Double>]?  // 0...1 across the image
    let imageSize: CGSize
    let arrows: [LegArrows]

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
    private static let outline = Color(white: 0.08)

    private static func kneeColor(_ state: LegArrows.State) -> Color {
        switch state {
        case .outside: Color(red: 0.24, green: 0.86, blue: 0.31)
        case .inside: Color(red: 0.94, green: 0.24, blue: 0.24)
        case .unloaded: Color(white: 0.59)
        }
    }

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
            draw(arrows, on: points, in: context)
        }
        .accessibilityHidden(true)
    }

    // The arrow rules of goata/preview.py. A hidden joint is NaN, so its arrow is skipped.
    private func draw(_ arrows: [LegArrows], on points: [CGPoint], in context: GraphicsContext) {
        // One side will do when the other is hidden.
        func middle(_ a: Int, _ b: Int) -> CGPoint? {
            let seen = [points[a], points[b]].filter { $0.x.isFinite && $0.y.isFinite }
            guard let first = seen.first, let last = seen.last else { return nil }
            return CGPoint(x: (first.x + last.x) / 2, y: (first.y + last.y) / 2)
        }
        guard let shoulders = middle(Landmark.leftShoulder, Landmark.rightShoulder),
            let hips = middle(Landmark.leftHip, Landmark.rightHip)
        else { return }
        let length = 0.6 * hypot(shoulders.x - hips.x, shoulders.y - hips.y)
        guard length > 0 else { return }
        for leg in arrows {
            let (knee, toe, legColor) =
                leg.foot == .left
                ? (Landmark.leftKnee, Landmark.leftFootIndex, Self.left)
                : (Landmark.rightKnee, Landmark.rightFootIndex, Self.right)
            for (joint, direction, color, dashed) in [
                (toe, leg.toe, legColor, false),
                (knee, leg.knee, Self.kneeColor(leg.state), leg.state == .inside),
            ] {
                let start = points[joint]
                guard let direction, start.x.isFinite, start.y.isFinite else { continue }
                let step = imageStep(direction)
                drawArrow(
                    from: start, step: CGVector(dx: length * step.x, dy: length * step.y),
                    color: color, dashed: dashed, in: context)
            }
        }
    }

    private func drawArrow(
        from start: CGPoint, step: CGVector, color: Color, dashed: Bool, in context: GraphicsContext
    ) {
        let end = CGPoint(x: start.x + step.dx, y: start.y + step.dy)
        var shaft = Path()
        shaft.move(to: start)
        shaft.addLine(to: end)
        // The head is two short lines back from the tip.
        let back = CGVector(dx: -0.3 * step.dx, dy: -0.3 * step.dy)
        let side = CGVector(dx: -0.6 * back.dy, dy: 0.6 * back.dx)
        var head = Path()
        for sign: CGFloat in [1, -1] {
            head.move(to: end)
            head.addLine(
                to: CGPoint(x: end.x + back.dx + sign * side.dx, y: end.y + back.dy + sign * side.dy))
        }
        // A dashed shaft is every other fifth. Butt caps keep the gaps open.
        let dash = dashed ? [hypot(step.dx, step.dy) / 5] : []
        for (width, ink) in [(CGFloat(8), Self.outline), (4, color)] {
            context.stroke(
                shaft, with: .color(ink),
                style: StrokeStyle(lineWidth: width, lineCap: dashed ? .butt : .round, dash: dash))
            context.stroke(
                head, with: .color(ink), style: StrokeStyle(lineWidth: width, lineCap: .round))
        }
    }
}
