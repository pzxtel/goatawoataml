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

@MainActor func shots() -> [Shot] {
    let (front, figure) = scores("goata_front"), (woata, _) = scores("woata_front")
    let (side, sideFigure) = scores("goata_side")
    let mixed = WalkScores(
        laws: zip(table.laws, [88.2, 41, nil, 49.6, 72, 100, nil, 55, 63]).map { law, score in
            LawResult(name: law.name, measurement: score, score: score,
                reason: score == nil ? "no front/back view" : nil)
        }, overall: 64.6, overallLaws: [], nContacts: 9, viewsSeen: [])
    let big = CGSize(width: 402, height: 874), bigWide = CGSize(width: 874, height: 402)
    let smallWide = CGSize(width: 568, height: 320)
    let live = ReadoutView(table: table, scores: mixed, savedCount: 3, tracking: true, poseRate: 29.8)
    let waiting = ReadoutView(table: table, poseRate: 29.8)
    let short = ReadoutView(table: table, scores: .notEnoughSteps(table), savedCount: 3, tracking: true, poseRate: 29.8)
    let after = ReadoutView(table: table, scores: side, savedCount: 4, poseRate: 29.8)
    let slow = ReadoutView(table: table, scores: woata, savedCount: 12, tracking: true, poseRate: 14.6)
    let off = ReadoutView(table: table, problem: "Camera access is off. Turn it on in Settings, under Privacy & Security, Camera.")
    let trouble = ReadoutView(table: table, scores: front, problem: "The camera is paused.", unsavedCount: 1, savedCount: 3)
    return [
        Shot(name: "01-small-live", view: screen(live, figure: figure)),
        Shot(name: "02-small-live-end", scroll: 1, view: screen(live, figure: figure)),
        Shot(name: "03-small-waiting", view: screen(waiting)),
        Shot(name: "04-small-not-enough-steps", view: screen(short, figure: figure)),
        Shot(name: "05-small-after-walk", view: screen(after)),
        Shot(name: "06-small-slow", view: screen(slow, figure: figure)),
        Shot(name: "07-small-camera-off", view: screen(off)),
        Shot(name: "08-small-paused-unsaved", view: screen(trouble)),
        Shot(name: "09-small-xxxlarge", type: .xxxLarge, view: screen(slow, figure: figure)),
        Shot(name: "10-small-largest-text", type: .accessibility5, view: screen(live, figure: figure)),
        Shot(name: "11-small-largest-text-end", type: .accessibility5, scroll: 1, view: screen(slow, figure: figure)),
        Shot(name: "12-small-largest-text-waiting", type: .accessibility5, view: screen(waiting)),
        Shot(name: "13a-small-largest-text-scrolled", type: .accessibility5, scroll: 0.12, view: screen(live, figure: figure)),
        Shot(name: "13b-small-largest-text-scrolled", type: .accessibility5, scroll: 0.24, view: screen(live, figure: figure)),
        Shot(name: "13c-small-largest-text-scrolled", type: .accessibility5, scroll: 0.79, view: screen(live, figure: figure)),
        Shot(name: "13d-small-largest-text-scrolled", type: .accessibility5, scroll: 0.88, view: screen(live, figure: figure)),
        Shot(name: "14-large-live", size: big, view: screen(live, figure: figure)),
        Shot(name: "15-large-live-dark", size: big, dark: true, view: screen(live, figure: figure)),
        Shot(name: "16-large-waiting-dark", size: big, dark: true, view: screen(waiting)),
        Shot(name: "17-large-landscape", size: bigWide, view: screen(after, figure: sideFigure, wide: true)),
        Shot(name: "18-large-landscape-dark", size: bigWide, dark: true, view: screen(live, figure: figure, wide: true)),
        Shot(name: "19-small-landscape", size: smallWide, view: screen(live, figure: figure, wide: true)),
        Shot(name: "20-small-landscape-largest-text", size: smallWide, type: .accessibility5, view: screen(live, figure: figure, wide: true)),
        Shot(name: "21-rules-error", type: .accessibility5, view: AnyView(RulesErrorView(error: ScoringError.unknownLaw("new_law")))),
        Shot(name: "22-large-largest-text", size: big, type: .accessibility5, dark: true, view: screen(live, figure: figure)),
    ]
}

@MainActor func scrollViews(_ view: UIView) -> [UIScrollView] {
    (view as? UIScrollView).map { [$0] } ?? view.subviews.flatMap(scrollViews)
}

@MainActor func spoken(_ item: NSObject) -> [String] {
    if item.isAccessibilityElement { return [item.accessibilityLabel ?? "-"] }
    let count = item.accessibilityElementCount()
    let children = count > 0 && count != NSNotFound
        ? (0..<count).compactMap { item.accessibilityElement(at: $0) as? NSObject }
        : (item as? UIView)?.subviews ?? []
    return children.flatMap(spoken)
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
