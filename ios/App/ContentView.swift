import AVFoundation
import GoataCore
import SwiftUI

struct ContentView: View {
    @StateObject private var camera = CameraPipeline()
    @StateObject private var model: AppModel
    @Environment(\.scenePhase) private var scenePhase

    init(table: LawTable) { _model = StateObject(wrappedValue: AppModel(table: table)) }

    var body: some View {
        SplitScreen(
            readout: ReadoutView(
                table: model.table, scores: model.readout, isLive: model.isLive,
                problem: camera.problem,
                unsavedCount: model.unsavedCount, savedCount: model.savedCount,
                tracking: model.tracking, poseRate: camera.poseRate)
        ) {
            ZStack {
                CameraPreview(session: camera.session, orientation: camera.orientation)
                StickFigureView(
                    landmarks: camera.landmarks, imageSize: camera.imageSize, arrows: model.arrows)
            }
        }
        .task { model.start(camera) }
        .onChange(of: camera.isRunning) { model.cameraChanged(isRunning: $0) }
        .onChange(of: scenePhase) { if $0 == .background { model.enterBackground(camera) } }
    }
}

private struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession
    let orientation: AVCaptureVideoOrientation

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }

    func makeUIView(context: Context) -> PreviewView {
        let view = PreviewView()
        view.previewLayer.session = session
        view.previewLayer.videoGravity = .resizeAspect  // the whole image, so a cut-off walker shows
        return view
    }

    func updateUIView(_ view: PreviewView, context: Context) {
        view.previewLayer.connection?.videoOrientation = orientation
    }
}
