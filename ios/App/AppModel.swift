import GoataCore
import UIKit

/// Connects the camera, gravity, scoring and saving, and holds what the screen shows.
@MainActor final class AppModel: ObservableObject {
    /// The open walk's scores, then the last finished walk's; nil until there is a walk.
    @Published private(set) var readout: WalkScores?
    /// Whether `readout` belongs to the open walk.
    @Published private(set) var isLive = false
    @Published private(set) var tracking = false
    /// The latest frame's knee and foot directions; empty without a pose or gravity.
    @Published private(set) var arrows: [LegArrows] = []
    @Published private(set) var savedCount = 0
    @Published private(set) var unsavedCount = 0

    let table: LawTable
    private let motion = Motion()
    private var store: RecordStore?

    init(table: LawTable) { self.table = table }

    func start(_ camera: CameraPipeline) {
        let motion = motion
        // The Files app and a PC can open this folder.
        let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let dataset = documents.appendingPathComponent("dataset")
        let store = RecordStore(table: table, dataset: dataset) { [weak self] saved, unsaved in
            DispatchQueue.main.async {
                self?.savedCount = saved
                self?.unsavedCount = unsaved
            }
        }
        self.store = store
        nonisolated(unsafe) let session = WalkSession(table: table)  // the camera's queue only

        let handle: @Sendable ([SessionEvent], [LegArrows]) -> Void = {
            [weak self] events, arrows in
            for case .finished(let walks) in events { store.save(walks) }
            let tracking = session.isTracking
            DispatchQueue.main.async { self?.show(events, tracking: tracking, arrows: arrows) }
        }
        camera.onResult = { result in
            let gravity = motion.gravity(at: result.hostTime, imageUp: result.imageUp)
            handle(
                session.add(
                    PoseFrame(
                        t: result.t, world: result.world, image: result.image,
                        visibility: result.visibility, gravity: gravity, aspect: result.aspect)),
                legArrows(world: result.world, visibility: result.visibility, gravity: gravity))
        }
        camera.onStop = { handle([.finished(session.finish())], []) }
        camera.start()
    }

    func cameraChanged(isRunning: Bool) {
        UIApplication.shared.isIdleTimerDisabled = isRunning
        isRunning ? motion.start() : motion.stop()
        store?.save([])  // space may have been freed while the app was away
    }

    /// Saves the open walk before iOS suspends the app, and tries again any that failed to save.
    func enterBackground(_ camera: CameraPipeline) {
        let task = BackgroundTask()
        camera.enterBackground { [store] in
            store?.save([])  // the camera saves nothing here if it had already stopped
            store?.afterSaves { DispatchQueue.main.async { task.end() } }
        }
    }

    private func show(_ events: [SessionEvent], tracking: Bool, arrows: [LegArrows]) {
        if self.tracking != tracking { self.tracking = tracking }
        if self.arrows != arrows { self.arrows = arrows }
        for event in events {
            switch event {
            case .readout(let scores):
                readout = scores ?? .notEnoughSteps(table)
                isLive = true
            case .finished(let walks):
                readout = walks.last?.scores ?? readout
                isLive = false
            }
        }
    }
}

/// Time to finish in the background, given back once: when the work is done or iOS wants it back.
@MainActor private final class BackgroundTask {
    private var id = UIBackgroundTaskIdentifier.invalid

    init() { id = UIApplication.shared.beginBackgroundTask { self.end() } }

    func end() {
        guard id != .invalid else { return }
        UIApplication.shared.endBackgroundTask(id)
        id = .invalid
    }
}
