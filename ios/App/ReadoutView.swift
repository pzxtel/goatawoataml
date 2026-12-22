import GoataCore
import SwiftUI

/// The camera with the readout below it, or beside it when the screen is wide.
struct SplitScreen<Camera: View>: View {
    let readout: ReadoutView
    @ViewBuilder let camera: Camera

    var body: some View {
        GeometryReader { screen in
            let size = screen.size
            let wide = size.width > size.height
            // One layout for both, so turning the phone keeps the same camera view.
            ZStack {
                camera
                    .frame(
                        width: wide ? size.width / 2 : size.width,
                        height: wide ? size.height : size.height * 0.4
                    )
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                readout
                    .frame(
                        width: wide ? size.width / 2 : size.width,
                        height: wide ? size.height : size.height * 0.6
                    )
                    .background(.background)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottomTrailing)
            }
        }
        .background(Color.black.ignoresSafeArea())
    }
}

/// The walk's scores, law by law.
struct ReadoutView: View {
    let table: LawTable
    var scores: WalkScores?  // nil = no walk seen yet
    var isLive = false  // the scores are the open walk's, not the last one's
    var problem: String?
    var unsavedCount = 0
    var savedCount = 0
    var tracking = false
    var poseRate = 0.0  // 0 = not known

    @Environment(\.dynamicTypeSize) private var typeSize
    @ScaledMetric(relativeTo: .largeTitle) private var overallSize = 64.0

    var body: some View {
        // Pinning anything would leave no room to read the rest of very large text.
        let large = typeSize.isAccessibilitySize
        let pinned = !large && problem == nil && unsavedCount == 0
        VStack(spacing: 0) {
            if pinned { overall.padding([.horizontal, .top]) }
            ScrollView {
                VStack(alignment: .leading, spacing: 8) {
                    messages
                    if !pinned { overall }
                    laws
                    if large {
                        Divider()
                        footer
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal)
                .padding(.vertical, 8)
            }
            // A new message scrolls back to the top, where it is shown.
            .id("\(problem ?? "") \(unsavedCount)")
            if !large {
                Divider()
                footer.padding(.horizontal).padding(.vertical, 8)
            }
        }
    }

    @ViewBuilder private var messages: some View {
        if let problem {
            Text(problem).font(.title3.bold())
        } else if scores == nil {
            Text("Walk past the camera with your whole body in view.").font(.title2)
        }
        if unsavedCount > 0 {
            Text(
                "Walks not saved: \(unsavedCount). Keep the app open: it tries again after the next walk."
            )
            .font(.headline)
        }
    }

    @ViewBuilder private var overall: some View {
        if let scores {
            let score = scores.overall.flatMap { score in
                wholeNumber(score) { overallLabel($0, table: table) }
            }
            let label = overallLabel(scores.overall, table: table)
            let heading = isLive ? "Overall" : "Last walk"
            let title = Text(heading).font(.headline)
            Group {
                if let score, let label {
                    let number = Text("\(score)").font(.system(size: overallSize, weight: .bold))
                    // "Borderline" is wider than a small panel: shrink it, don't split it.
                    let word = Text(label.uppercased()).font(.title.bold())
                        .lineLimit(1).minimumScaleFactor(0.5)
                    if typeSize.isAccessibilitySize {
                        VStack(alignment: .leading, spacing: 0) {
                            title
                            number
                            word
                        }
                    } else {
                        HStack(alignment: .lastTextBaseline) {
                            number
                            VStack(alignment: .leading, spacing: 0) {
                                title
                                word
                            }
                        }
                    }
                } else {
                    VStack(alignment: .leading, spacing: 0) {
                        title
                        Text("Can't tell").font(.title.bold())
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(
                score.map { "\(heading): \($0) out of 100, \(label ?? "")." }
                    ?? "\(heading): can't tell.")
        }
    }

    @ViewBuilder private var laws: some View {
        if let scores {
            rows(scores, experimental: false)
            Divider()
            rows(scores, experimental: true)
        }
    }

    private func rows(_ scores: WalkScores, experimental: Bool) -> some View {
        ForEach(
            zip(table.laws, scores.laws).filter { $0.0.experimental == experimental }, id: \.0.name
        ) { law, result in
            row(law, result)
        }
    }

    private func row(_ law: LawSpec, _ result: LawResult) -> some View {
        let score = result.score.flatMap { score in
            wholeNumber(score) { lawLabel($0, table: table) }
        }
        let label = lawLabel(result.score, table: table)
        let note = law.experimental ? "Not counted in the overall" : nil
        let spoken =
            score.map { "\($0) out of 100, \(label)." }
            ?? "can't tell, \(result.reason ?? "no measurement")."
        return pair {
            VStack(alignment: .leading) {
                Text(law.label)
                if let note { Text(note).font(.subheadline) }
            }
            if !typeSize.isAccessibilitySize { Spacer() }
            if let score {
                Text("\(Text("\(score)").bold().monospacedDigit()) \(label)")
            } else {
                VStack(alignment: typeSize.isAccessibilitySize ? .leading : .trailing) {
                    Text("can't tell")
                    if let reason = result.reason { Text(reason).font(.subheadline) }
                }
                .multilineTextAlignment(typeSize.isAccessibilitySize ? .leading : .trailing)
            }
        }
        .font(.title3)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(law.label): \(spoken)" + (note.map { " \($0)." } ?? ""))
    }

    private var footer: some View {
        VStack(alignment: .leading, spacing: 4) {
            pair {
                Text("Walks saved: \(savedCount)")
                if !typeSize.isAccessibilitySize { Spacer() }
                Label {
                    Text(tracking ? "Tracking" : "Not tracking")
                } icon: {
                    Image(systemName: tracking ? "circle.fill" : "circle")
                        .foregroundStyle(tracking ? Color.green : Color.secondary)
                }
                .accessibilityElement(children: .combine)
            }
            if poseRate > 0 {
                let slow = { (rate: Double) in isTooSlow(fps: rate, table: table) }
                if slow(poseRate) { Text("Too slow for heel timing").bold() }
                Text("\(wholeNumber(poseRate, label: slow) ?? 0) poses a second")
            }
        }
        .font(.subheadline)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    /// Side by side, or stacked when the text is very large.
    @ViewBuilder private func pair<Content: View>(
        @ViewBuilder _ content: () -> Content
    ) -> some View {
        if typeSize.isAccessibilitySize {
            VStack(alignment: .leading, content: content)
        } else {
            HStack(alignment: .firstTextBaseline, content: content)
        }
    }
}

/// Shown when the scoring rules can't be read: no scores are better than wrong ones.
struct RulesErrorView: View {
    let error: any Error

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                Text("The scoring rules can't be read, so walks can't be scored.").font(.title2.bold())
                Text("Install the app again.").font(.title3)
                Text(String(describing: error)).font(.footnote)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding()
        }
    }
}
