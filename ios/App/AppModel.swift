import GoataCore
import UIKit

/// Connects the camera, gravity, scoring and saving, and holds what the screen shows.
@MainActor final class AppModel: ObservableObject {
    /// The open walk's scores, then the last finished walk's; nil until there is a walk.
    @Published private(set) var readout: WalkScores?
    @Published private(set) var tracking = false
    @Published private(set) var savedCount = 0
    @Published private(set) var unsavedCount = 0

    let table: LawTable
    private let motion = Motion()
    private var store: RecordStore?
    private var backgroundTask = UIBackgroundTaskIdentifier.invalid

    init(table: LawTable) { self.table = table }

    func start(_ camera: CameraPipeline) {
        let motion = motion
        let store = RecordStore(table: table) { [weak self] saved, unsaved in
            DispatchQueue.main.async {
                self?.savedCount = saved
                self?.unsavedCount = unsaved
            }
        }
        self.store = store
        nonisolated(unsafe) let session = WalkSession(table: table)  // the camera's queue only

        let handle: @Sendable ([SessionEvent]) -> Void = { [weak self] events in
            for case .finished(let walks) in events { store.save(walks) }
            let tracking = session.isTracking
            DispatchQueue.main.async { self?.show(events, tracking: tracking) }
        }
        camera.onResult = { result in
            handle(
                session.add(
                    PoseFrame(
                        t: result.t, world: result.world, image: result.image,
                        visibility: result.visibility,
                        gravity: motion.gravity(at: result.hostTime, imageUp: result.imageUp))))
        }
        camera.onStop = { handle([.finished(session.finish())]) }
        camera.start()
    }

    func cameraChanged(isRunning: Bool) {
        UIApplication.shared.isIdleTimerDisabled = isRunning
        isRunning ? motion.start() : motion.stop()
    }

    /// Saves the open walk before iOS suspends the app.
    func enterBackground(_ camera: CameraPipeline) {
        let task = UIApplication.shared.beginBackgroundTask { [weak self] in
            guard let self else { return }
            UIApplication.shared.endBackgroundTask(backgroundTask)
        }
        backgroundTask = task
        camera.enterBackground { [store] in
            store?.afterSaves {
                DispatchQueue.main.async { UIApplication.shared.endBackgroundTask(task) }
            }
        }
    }

    private func show(_ events: [SessionEvent], tracking: Bool) {
        if self.tracking != tracking { self.tracking = tracking }
        for event in events {
            switch event {
            case .readout(let scores): readout = scores ?? .notEnoughSteps(table)
            case .finished(let walks): readout = walks.last?.scores ?? readout
            }
        }
    }
}
