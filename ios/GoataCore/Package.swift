// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "GoataCore",
    platforms: [.iOS(.v15), .macOS(.v13)],
    products: [.library(name: "GoataCore", targets: ["GoataCore"])],
    targets: [
        .target(name: "GoataCore"),
        .testTarget(name: "GoataCoreTests", dependencies: ["GoataCore"]),
    ]
)
