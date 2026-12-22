import AVFoundation
import SwiftUI

struct ContentView: View {
    @StateObject private var camera = CameraPipeline()

    var body: some View {
        ZStack {
            Group {
                Color.black
                CameraPreview(session: camera.session, orientation: camera.orientation)
                StickFigureView(landmarks: camera.landmarks, imageSize: camera.imageSize)
            }
            .ignoresSafeArea()
            if let problem = camera.problem {
                Text(problem)
                    .padding()
                    .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 12))
                    .padding()
            }
        }
        .task { camera.start() }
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
        view.previewLayer.videoGravity = .resizeAspectFill
        return view
    }

    func updateUIView(_ view: PreviewView, context: Context) {
        view.previewLayer.connection?.videoOrientation = orientation
    }
}
