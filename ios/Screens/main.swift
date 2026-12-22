// Temporary: renders the readout with synthetic walks, for looking at it.
@testable import GoataCore
import SwiftUI
import UIKit

let golden = Bundle.main.bundleURL.appendingPathComponent("golden")
let table = try! LawTable.load(golden.appendingPathComponent("laws.json"))
let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]

@MainActor func scores(_ name: String) -> (WalkScores, [SIMD2<Double>]) {
    let track = try! Track(npz: NPZ.read(golden.appendingPathComponent(name + ".npz")))
    return (scoreWalk(track, table: table), track.image[track.count / 2])
}

struct Shot {
    let name: String
    var size = CGSize(width: 320, height: 568)
    var type = DynamicTypeSize.large
    var dark = false
    var scroll: CGFloat = 0  // 1 = the end
    let view: AnyView
}

@MainActor func screen(_ readout: ReadoutView, figure: [SIMD2<Double>]? = nil, wide: Bool = false) -> AnyView {
    let size = wide ? CGSize(width: 1280, height: 720) : CGSize(width: 720, height: 1280)
    return AnyView(SplitScreen(readout: readout) {
        ZStack {
            Color(white: 0.35).aspectRatio(size.width / size.height, contentMode: .fit)
            StickFigureView(landmarks: figure, imageSize: size)
        }
    })
}

@MainActor func load(_ name: String) -> Track {
    try! Track(npz: NPZ.read(golden.appendingPathComponent(name + ".npz")))
}

@MainActor func shots() -> [Shot] {
    let (front, figure) = scores("goata_front"), (side, sideFigure) = scores("goata_side")
    var between = load("goata_front")  // half way to the woata walk, for middling scores
    let woata = load("woata_front")
    for f in 0..<between.count {
        for i in 0..<Landmark.count { between.world[f][i] = (between.world[f][i] + woata.world[f][i]) / 2 }
    }
    let lowRate = load("raw_low_fps_piece0")
    let big = CGSize(width: 402, height: 874), bigWide = CGSize(width: 874, height: 402)
    let smallWide = CGSize(width: 568, height: 320)
    let stopped = "The camera stopped. Close the app and open it again.", paused = "The camera is paused."

    let live = ReadoutView(table: table, scores: scoreWalk(between, table: table), isLive: true, savedCount: 3, tracking: true, poseRate: 30)
    let waiting = ReadoutView(table: table, poseRate: 30)
    let short = ReadoutView(table: table, scores: .notEnoughSteps(table), isLive: true, savedCount: 3, tracking: true, poseRate: 30)
    let last = ReadoutView(table: table, scores: side, savedCount: 4, poseRate: 30)
    let lastShort = ReadoutView(table: table, scores: .notEnoughSteps(table), savedCount: 4, poseRate: 30)
    let slow = ReadoutView(table: table, scores: scoreWalk(lowRate, table: table), isLive: true, savedCount: 12, tracking: true, poseRate: medianRate(lowRate.t))
    let off = ReadoutView(table: table, problem: "Camera access is off. Turn it on in Settings, under Privacy & Security, Camera.")
    let pausedLast = ReadoutView(table: table, scores: front, problem: paused, savedCount: 3)
    let stoppedLast = ReadoutView(table: table, scores: front, problem: stopped, savedCount: 3)
    let unsaved = ReadoutView(table: table, scores: front, unsavedCount: 1, savedCount: 3, poseRate: 30)
    let both = ReadoutView(table: table, scores: front, problem: stopped, unsavedCount: 1, savedCount: 3)
    let largest = DynamicTypeSize.accessibility5
    return [
        Shot(name: "01-small-live", view: screen(live, figure: figure)),
        Shot(name: "02-small-live-end", scroll: 1, view: screen(live, figure: figure)),
        Shot(name: "03-small-waiting", view: screen(waiting)),
        Shot(name: "04-small-not-enough-steps", view: screen(short, figure: figure)),
        Shot(name: "05-small-last-walk", view: screen(last)),
        Shot(name: "06-small-last-walk-cant-tell", view: screen(lastShort)),
        Shot(name: "07-small-slow", view: screen(slow, figure: figure)),
        Shot(name: "08-small-camera-off", view: screen(off)),
        Shot(name: "09-small-paused-last-walk", view: screen(pausedLast)),
        Shot(name: "10-small-stopped-last-walk", view: screen(stoppedLast)),
        Shot(name: "11-small-unsaved", view: screen(unsaved)),
        Shot(name: "12-small-stopped-unsaved-xxxlarge", type: .xxxLarge, view: screen(both)),
        Shot(name: "13-small-live-xxxlarge", type: .xxxLarge, view: screen(live, figure: figure)),
        Shot(name: "14-small-slow-xxxlarge", type: .xxxLarge, view: screen(slow, figure: figure)),
        Shot(name: "15-small-largest-text-live", type: largest, view: screen(live, figure: figure)),
        Shot(name: "16-small-largest-text-paused", type: largest, view: screen(pausedLast)),
        Shot(name: "17-small-largest-text-stopped", type: largest, view: screen(stoppedLast)),
        Shot(name: "18-small-largest-text-stopped-scrolled", type: largest, scroll: 0.13, view: screen(stoppedLast)),
        Shot(name: "19-small-largest-text-slow-end", type: largest, scroll: 1, view: screen(slow, figure: figure)),
        Shot(name: "20-small-largest-text-waiting", type: largest, view: screen(waiting)),
        Shot(name: "21-small-largest-text-iabh", type: largest, scroll: 0.82, view: screen(live, figure: figure)),
        Shot(name: "22-small-largest-text-rules-error", type: largest, view: AnyView(RulesErrorView(error: ScoringError.unknownLaw("new_law")))),
        Shot(name: "23-large-live", size: big, view: screen(live, figure: figure)),
        Shot(name: "24-large-last-walk-dark", size: big, dark: true, view: screen(last)),
        Shot(name: "25-large-stopped-dark", size: big, dark: true, view: screen(stoppedLast)),
        Shot(name: "26-large-slow", size: big, view: screen(slow, figure: figure)),
        Shot(name: "27-large-largest-text-dark", size: big, type: largest, dark: true, view: screen(live, figure: figure)),
        Shot(name: "28-large-landscape", size: bigWide, view: screen(live, figure: sideFigure, wide: true)),
        Shot(name: "29-small-landscape-live", size: smallWide, view: screen(live, figure: figure, wide: true)),
        Shot(name: "30-small-landscape-stopped", size: smallWide, view: screen(stoppedLast, wide: true)),
        Shot(name: "31-small-landscape-largest-text", size: smallWide, type: largest, view: screen(stoppedLast, wide: true)),
    ]
}

@MainActor func scrollViews(_ view: UIView) -> [UIScrollView] {
    (view as? UIScrollView).map { [$0] } ?? view.subviews.flatMap(scrollViews)
}

@MainActor func render(_ shot: Shot, _ scene: UIWindowScene) async {
    let host = UIHostingController(rootView: shot.view.environment(\.dynamicTypeSize, shot.type))
    let window = UIWindow(windowScene: scene)
    window.frame = CGRect(origin: .zero, size: shot.size)
    window.overrideUserInterfaceStyle = shot.dark ? .dark : .light
    window.rootViewController = host
    window.isHidden = false
    window.layoutIfNeeded()
    let (w, h) = (shot.size.width, shot.size.height)
    let wanted: UIEdgeInsets =
        w == 320 ? .init(top: 20, left: 0, bottom: 0, right: 0)
        : w == 402 ? .init(top: 59, left: 0, bottom: 34, right: 0)
        : w == 874 ? .init(top: 0, left: 59, bottom: 21, right: 59) : .zero
    let own = window.safeAreaInsets
    host.additionalSafeAreaInsets = .init(
        top: wanted.top - own.top, left: wanted.left - own.left,
        bottom: wanted.bottom - own.bottom, right: wanted.right - own.right)
    try? await Task.sleep(nanoseconds: 700_000_000)
    for scroll in scrollViews(host.view) {
        print(shot.name, "size", w, h, "safe", host.view.safeAreaInsets.top, "scroll", scroll.frame.size, "content", scroll.contentSize)
        if shot.scroll > 0 {
            scroll.contentOffset.y = shot.scroll * max(0, scroll.contentSize.height - scroll.bounds.height + scroll.adjustedContentInset.bottom)
        }
    }
    try? await Task.sleep(nanoseconds: 300_000_000)
    print(shot.name, "spoken", spoken(host.view))
    let format = UIGraphicsImageRendererFormat(); format.scale = 2; format.preferredRange = .standard
    let png = UIGraphicsImageRenderer(size: shot.size, format: format).pngData { _ in
        window.drawHierarchy(in: window.bounds, afterScreenUpdates: true)
    }
    try! png.write(to: documents.appendingPathComponent(shot.name + ".png"))
    window.isHidden = true
}

final class Delegate: UIResponder, UIApplicationDelegate {
    func application(_ application: UIApplication, didFinishLaunchingWithOptions _: [UIApplication.LaunchOptionsKey: Any]?) -> Bool {
        Task { @MainActor in
            while UIApplication.shared.connectedScenes.first as? UIWindowScene == nil {
                try? await Task.sleep(nanoseconds: 100_000_000)
            }
            let scene = UIApplication.shared.connectedScenes.first as! UIWindowScene
            for shot in shots() { await render(shot, scene) }
            print("done")
            exit(0)
        }
        return true
    }
}
UIApplicationMain(CommandLine.argc, CommandLine.unsafeArgv, nil, NSStringFromClass(Delegate.self))
